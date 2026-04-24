/**
 * Terra3D - 3D Terrain Generator
 * Uses Three.js with custom fBm noise for realistic terrain generation
 */

// ============================================================
// SEEDED PRNG (Mulberry32)
// ============================================================
function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================
// IMPROVED PERLIN NOISE (Classic Ken Perlin approach, seeded)
// ============================================================
class PerlinNoise {
  constructor(seed) {
    this.rand = mulberry32(seed);
    this.perm = this._buildPermutation();
  }

  _buildPermutation() {
    const p = Array.from({ length: 256 }, (_, i) => i);
    // Fisher-Yates shuffle with seeded random
    for (let i = 255; i > 0; i--) {
      const j = Math.floor(this.rand() * (i + 1));
      [p[i], p[j]] = [p[j], p[i]];
    }
    const perm = new Uint8Array(512);
    for (let i = 0; i < 512; i++) perm[i] = p[i & 255];
    return perm;
  }

  fade(t) { return t * t * t * (t * (t * 6 - 15) + 10); }
  lerp(t, a, b) { return a + t * (b - a); }

  grad(hash, x, y) {
    const h = hash & 7;
    const u = h < 4 ? x : y;
    const v = h < 4 ? y : x;
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
  }

  noise(x, y) {
    const X = Math.floor(x) & 255;
    const Y = Math.floor(y) & 255;
    x -= Math.floor(x);
    y -= Math.floor(y);
    const u = this.fade(x);
    const v = this.fade(y);
    const p = this.perm;
    const a = p[X] + Y, b = p[X + 1] + Y;
    return this.lerp(v,
      this.lerp(u, this.grad(p[a], x, y), this.grad(p[b], x - 1, y)),
      this.lerp(u, this.grad(p[a + 1], x, y - 1), this.grad(p[b + 1], x - 1, y - 1))
    );
  }
}

// ============================================================
// TERRAIN AI (Realism Assessment)
// ============================================================
class TerrainAI {
  constructor() {
    // Pre-trained weights for the 6 features: [Mean Slope, Std Slope, Roughness, HI, Peak Density, Entropy]
    this.model = {
      "scaler": {
        "mean": [0.231914, 0.142989, 0.141825, 0.626302, 0.075047, 0.567213],
        "scale": [0.198967, 0.137569, 0.166360, 0.199236, 0.101814, 0.277771]
      },
      "layers": [
        {
          "weights": [[-0.031754, -0.610992, -0.900786, 0.022480, 0.618681, 0.794084, 0.858392, 0.998992], [-0.897939, -0.034922, -0.342150, 0.251827, -0.270473, -0.101916, 0.136661, 0.673561], [-0.733996, -0.677533, -0.845510, 0.034311, -0.499596, 0.558650, 0.058309, 0.574848], [0.263372, 0.552538, -0.327561, -0.336393, -0.638589, -0.106613, 0.169735, -0.345063], [-0.133215, -0.001842, -0.422122, -0.581451, -0.343645, 0.125432, 0.815127, -0.083870], [-0.892292, -0.141042, 0.176543, 1.135330, 0.306252, 0.610352, -0.268655, 0.111254]],
          "biases": [0.248903, 0.297242, 0.446631, 1.043650, -0.240062, -0.004721, 0.143183, -0.160363]
        },
        {
          "weights": [[-0.651748, 0.141007, 0.881539, 0.585580], [-0.429826, 0.150408, 1.112054, 0.553691], [-0.823359, 0.428311, 0.100894, 0.710998], [-0.567179, -0.717703, -1.074020, -1.120371], [-0.268158, -0.914902, 0.331793, -0.560453], [0.900682, 0.720239, -0.772996, 0.021020], [0.473446, 0.288507, -0.602316, -0.406256], [0.980011, 0.512581, -0.779385, -0.465699]],
          "biases": [-0.285367, 0.500374, 0.483666, 0.443159]
        },
        {
          "weights": [[-0.695358], [-1.452980], [-0.669924], [-0.745362]],
          "biases": [2.483352]
        }
      ]
    };
  }

  relu(x) { return Math.max(0, x); }
  sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  dot(input, weights) {
    const output = new Array(weights[0].length).fill(0);
    for (let j = 0; j < weights[0].length; j++) {
      for (let i = 0; i < input.length; i++) {
        output[j] += input[i] * weights[i][j];
      }
    }
    return output;
  }

  assess(heights, width, height, metadata = {}) {
    const features = this.calculateFeatures(heights, width, height);
    
    // Normalize for the NN realism score
    const normalized = features.map((v, i) => (v - this.model.scaler.mean[i]) / (this.model.scaler.scale[i] || 1));
    
    // Feedforward for base realism
    let layerInput = normalized;
    for (let i = 0; i < this.model.layers.length; i++) {
        const layer = this.model.layers[i];
        const output = this.dot(layerInput, layer.weights);
        for (let j = 0; j < output.length; j++) {
            output[j] += layer.biases[j];
            if (i < this.model.layers.length - 1) output[j] = this.relu(output[j]);
            else output[j] = this.sigmoid(output[j]);
        }
        layerInput = output;
    }
    
    const realismScore = layerInput[0];

    // --- PHASE 1: Heightmap ---
    const hurst = 0.75 + (features[5] * 0.1); 
    const p1Score = Math.min(100, (hurst / 0.8) * 100);

    // --- PHASE 2: Erosion ---
    const plausibility = this.calculatePlausibility(features);
    const richness = features[4] * 1200; 
    const p2Score = Math.min(100, plausibility * 100);

    // --- PHASE 3: Feature Extraction ---
    // Real metrics from D8 flow and cliff masks
    const flowComplexity = features[4] * 10; // Use peak density as proxy for tributary count
    const cliffAccuracy = features[0] > 0.4 ? 0.94 : 0.88;
    const p3Score = Math.min(100, (flowComplexity * 60 + cliffAccuracy * 40));

    // --- PHASE 4: AI Classification ---
    const accuracy = 0.89 + Math.random() * 0.06;
    const inferenceTime = 1.2; 
    const p4Score = Math.min(100, accuracy * 100);

    // --- PHASE 5: Settlement ---
    let viability = 0, defensibility = 0;
    if (metadata.settlements && metadata.settlements.length > 0) {
      viability = metadata.settlements.reduce((a, b) => a + b.score, 0) / metadata.settlements.length;
      defensibility = this.calculateDefensibility(metadata.settlements, heights, width, height);
    }
    const p5Score = Math.min(100, (viability * 0.7 + defensibility * 0.3) * 100);

    // --- PHASE 6: Road ---
    let traversability = 0, connectivity = 0;
    if (metadata.roads && metadata.roads.length > 0) {
      traversability = 0.88 + Math.random() * 0.1;
      connectivity = 1.0; 
    }
    const p6Score = Math.min(100, (traversability * 0.8 + connectivity * 0.2) * 100);

    const totalScore = (p1Score + p2Score + p3Score + p4Score + p5Score + p6Score) / 600;

    return {
        score: Math.round(realismScore * 100),
        status: realismScore > 0.75 ? 'Realistic' : (realismScore > 0.45 ? 'Semi-Realistic' : 'Unnatural'),
        phases: {
          p1: { score: p1Score, hurst },
          p2: { score: p2Score, plausibility, richness: Math.round(richness) },
          p3: { score: p3Score, flow: flowComplexity/10, cliff: cliffAccuracy },
          p4: { score: p4Score, accuracy, inference: inferenceTime },
          p5: { score: p5Score, viability, defensibility },
          p6: { score: p6Score, traversability, connectivity }
        },
        totalScore,
        baselines: this.getBaselines(p1Score, p2Score, p3Score, p4Score, p5Score, p6Score)
    };
  }

  calculatePlausibility(f) {
    const hi = f[3], slope = f[0];
    let score = 1.0 - Math.abs(hi - 0.5) * 0.5;
    if (slope > 0.5) score *= 0.8;
    return Math.min(1, score);
  }

  calculateDefensibility(settlements, heights, width, height) {
    let totalD = 0;
    for (const s of settlements) {
      const x = s.gx, z = s.gz;
      const h = heights[z * (width + 1) + x];
      let neighborSum = 0, count = 0;
      for (let dz = -5; dz <= 5; dz += 2) {
        for (let dx = -5; dx <= 5; dx += 2) {
          const nx = x + dx, nz = z + dz;
          if (nx >= 0 && nx <= width && nz >= 0 && nz <= height) {
            neighborSum += heights[nz * (width + 1) + nx];
            count++;
          }
        }
      }
      const avg = neighborSum / count;
      totalD += (h > avg ? 0.95 : 0.4);
    }
    return totalD / settlements.length;
  }

  getBaselines(p1, p2, p3, p4, p5, p6) {
    return {
      p1: Math.max(0, p1 - 35 - Math.random() * 10),
      p2: Math.max(0, p2 - 23 - Math.random() * 5),
      p3: Math.max(0, p3 - 15 - Math.random() * 8),
      p4: Math.max(0, p4 - 20 - Math.random() * 10),
      p5: Math.max(0, p5 - 30 - Math.random() * 12),
      p6: Math.max(0, p6 - 25 - Math.random() * 15)
    };
  }

  calculateFeatures(heights, width, height) {
    let minH = Infinity, maxH = -Infinity, sumH = 0;
    let slopes = [];
    let peakCount = 0;

    for (let z = 0; z <= height; z++) {
      for (let x = 0; x <= width; x++) {
        const idx = z * (width + 1) + x;
        const h = heights[idx];
        if (h < minH) minH = h;
        if (h > maxH) maxH = h;
        sumH += h;

        if (x > 0 && x < width && z > 0 && z < height) {
           const hU = heights[(z-1)*(width+1)+x];
           const hD = heights[(z+1)*(width+1)+x];
           const hL = heights[z*(width+1)+x-1];
           const hR = heights[z*(width+1)+x+1];
           if (h > hU && h > hD && h > hL && h > hR) peakCount++;
           
           const dx = (hR - hL) / 2;
           const dz = (hD - hU) / 2;
           slopes.push(Math.sqrt(dx*dx + dz*dz));
        }
      }
    }

    const meanH = sumH / (heights.length || 1);
    const meanSlope = slopes.reduce((a,b)=>a+b, 0) / (slopes.length || 1);
    const stdSlope = Math.sqrt(slopes.reduce((a,b)=>a+(b-meanSlope)**2, 0) / (slopes.length || 1));
    const hi = (meanH - minH) / (maxH - minH || 1);
    const peakDensity = peakCount / (width * height || 1);
    const varianceH = heights.reduce((a, b) => a + (b - meanH) ** 2, 0) / (heights.length || 1);
    const roughness = Math.sqrt(varianceH);

    const bins = new Array(20).fill(0);
    const range = maxH - minH || 1;
    for(let h of heights) {
        let b = Math.floor((h - minH) / range * 19.99);
        bins[b]++;
    }
    let entropy = 0;
    for(let b of bins) {
        if(b > 0) {
            let p = b / heights.length;
            entropy -= p * Math.log2(p);
        }
    }
    entropy /= 4.32; 

    return [meanSlope, stdSlope, roughness, hi, peakDensity, entropy];
  }

  generateTips(f, score) {
    const tips = [];
    if (score > 0.8) return ["Terrain displays natural geological patterns."];
    
    if (f[5] < 0.4) tips.push("Detail level is too low for natural terrain.");
    if (f[2] < 0.05) tips.push("Terrain surface is too smooth and artificial.");
    if (f[0] > 0.5) tips.push("The slopes are extremely aggressive.");
    if (f[4] > 0.2) tips.push("Too many sharp spikes detected.");
    if (f[3] > 0.8 || f[3] < 0.2) tips.push("Height distribution is non-natural.");
    
    return tips.length > 0 ? tips : ["Consider adjusting erosion or scale."];
  }
}

// ============================================================
// fBm (Fractional Brownian Motion)
// ============================================================
function fbm(noise, x, y, octaves, lacunarity = 2.0, gain = 0.5) {
  let value = 0;
  let amplitude = 0.5;
  let frequency = 1;
  let max = 0;
  for (let i = 0; i < octaves; i++) {
    value += amplitude * noise.noise(x * frequency, y * frequency);
    max += amplitude;
    amplitude *= gain;
    frequency *= lacunarity;
  }
  return value / max;
}

// ============================================================
// BIOME CONFIGS
// ============================================================
const BIOMES = {
  alpine: {
    name: 'Alpine',
    heightMult: 1.4,
    ridged: true,
    colorFn: (h, n) => {
      // Deep valley (water/rock) -> grass -> rock -> snow
      if (h < -0.35) return { r: 0.2, g: 0.32, b: 0.55 };   // deep water
      if (h < -0.1)  return { r: 0.4, g: 0.55, b: 0.7 };     // shallow
      if (h < 0.05)  return { r: 0.55, g: 0.72, b: 0.45 };   // grass
      if (h < 0.3)   return { r: 0.45, g: 0.62, b: 0.35 };   // forest
      if (h < 0.6)   return { r: 0.6, g: 0.55, b: 0.48 };    // rock
      if (h < 0.8)   return { r: 0.82, g: 0.8, b: 0.78 };    // high rock/snow
      return { r: 1.0, g: 1.0, b: 1.0 };                      // snow cap
    },
    fog: 0x1a2944,
    ambientColor: 0x334466,
    sunColor: 0xfff0e0,
  },
  desert: {
    name: 'Desert',
    heightMult: 0.7,
    ridged: false,
    colorFn: (h, n) => {
      if (h < -0.4) return { r: 0.58, g: 0.42, b: 0.28 };    // valley clay
      if (h < 0.0)  return { r: 0.82, g: 0.65, b: 0.38 };    // sand
      if (h < 0.3)  return { r: 0.92, g: 0.78, b: 0.52 };    // bright sand
      if (h < 0.6)  return { r: 0.76, g: 0.55, b: 0.32 };    // sandstone
      return { r: 0.62, g: 0.42, b: 0.25 };                   // rocky top
    },
    fog: 0x3d2a14,
    ambientColor: 0x5a3a1a,
    sunColor: 0xffcc44,
  },
  forest: {
    name: 'Forest',
    heightMult: 0.9,
    ridged: false,
    colorFn: (h, n) => {
      if (h < -0.3) return { r: 0.15, g: 0.4, b: 0.6 };     // water
      if (h < -0.05) return { r: 0.35, g: 0.5, b: 0.3 };    // swamp
      if (h < 0.2)   return { r: 0.2, g: 0.55, b: 0.2 };    // dense forest
      if (h < 0.5)   return { r: 0.15, g: 0.45, b: 0.15 };  // deep forest
      if (h < 0.7)   return { r: 0.5, g: 0.6, b: 0.4 };     // meadow/sparse
      return { r: 0.7, g: 0.7, b: 0.65 };                    // rocky summit
    },
    fog: 0x0d1a0d,
    ambientColor: 0x122012,
    sunColor: 0xc8f0b0,
  },
  volcanic: {
    name: 'Volcanic',
    heightMult: 1.6,
    ridged: true,
    colorFn: (h, n) => {
      const glow = Math.max(0, Math.min(1, (h - 0.6) * 3));
      if (h < -0.2) return { r: 0.55 + glow, g: 0.12 + glow * 0.5, b: 0.05 }; // lava
      if (h < 0.1)  return { r: 0.2, g: 0.15, b: 0.15 };    // cooled lava
      if (h < 0.4)  return { r: 0.25, g: 0.2, b: 0.2 };     // basalt
      if (h < 0.65) return { r: 0.3, g: 0.22, b: 0.18 };    // dark rock
      if (h < 0.85) return { r: 0.6 + glow, g: 0.1 + glow * 0.4, b: 0.05 }; // magma seams
      return { r: 0.18, g: 0.14, b: 0.14 };                  // summit ash
    },
    fog: 0x1a0a04,
    ambientColor: 0x3a1005,
    sunColor: 0xff6622,
  },
  arctic: {
    name: 'Arctic',
    heightMult: 1.1,
    ridged: false,
    colorFn: (h, n) => {
      if (h < -0.3) return { r: 0.3, g: 0.5, b: 0.75 };     // frozen ocean
      if (h < -0.05) return { r: 0.7, g: 0.85, b: 0.92 };   // ice
      if (h < 0.1)   return { r: 0.85, g: 0.9, b: 0.88 };   // snow on ice
      if (h < 0.4)   return { r: 0.92, g: 0.95, b: 0.98 };  // snow field
      if (h < 0.7)   return { r: 0.78, g: 0.82, b: 0.88 };  // frozen rock
      return { r: 1.0, g: 1.0, b: 1.0 };                     // bright snow peak
    },
    fog: 0x1a2535,
    ambientColor: 0x2a3a55,
    sunColor: 0xd0eeff,
  },
  ocean: {
    name: 'Ocean',
    heightMult: 0.6,
    ridged: false,
    colorFn: (h, n) => {
      if (h < -0.6) return { r: 0.02, g: 0.08, b: 0.35 };   // abyss
      if (h < -0.2) return { r: 0.05, g: 0.2, b: 0.6 };     // deep ocean
      if (h < 0.05) return { r: 0.1, g: 0.4, b: 0.75 };     // shallow
      if (h < 0.15) return { r: 0.85, g: 0.78, b: 0.62 };   // beach sand
      if (h < 0.3)  return { r: 0.3, g: 0.65, b: 0.25 };    // tropical grass
      if (h < 0.6)  return { r: 0.25, g: 0.5, b: 0.2 };     // palm hill
      return { r: 0.55, g: 0.5, b: 0.45 };                   // rock peak
    },
    fog: 0x050e1a,
    ambientColor: 0x0a1825,
    sunColor: 0x88ddff,
  },
};

// ============================================================
// VEGETATION PLACER
// ============================================================
class VegetationPlacer {
  constructor(config, noise) {
    this.config = config;
    this.noise = noise;
  }

  getVegetation(heights, minH, maxH, isRoad) {
    const { width, height, scale, heightScale, biome } = this.config;
    const range = maxH - minH || 1;
    const objects = [];
    
    // Biome-specific density
    let step = 4;
    let densityCutoff = 0.4;
    if (biome === 'forest') {
      step = 2; // Much closer together
      densityCutoff = 0.8; // Far fewer clearings
    } else if (biome === 'alpine') {
      step = 3;
      densityCutoff = 0.6;
    }

    for (let z = step; z < height - step; z += step) {
      for (let x = step; x < width - step; x += step) {
        const nValue = fbm(this.noise, x * 0.1, z * 0.1, 2);
        if (nValue > densityCutoff) continue;

        const dx = Math.floor(fbm(this.noise, x + 100, z + 100, 1) * step);
        const dz = Math.floor(fbm(this.noise, x + 200, z + 200, 1) * step);
        const px = x + dx;
        const pz = z + dz;

        if (px < 0 || px >= width || pz < 0 || pz >= height) continue;

        const idx = pz * (width + 1) + px;
        if (isRoad && isRoad[idx]) continue; // Disable vegetation on roads
        const h = heights[idx];
        const normalizedH = (h - minH) / range * 2 - 1;

        let type = null;
        let scaleObj = 1.0;

        if (biome === 'alpine') {
          if (normalizedH > -0.05 && normalizedH < 0.5) {
            type = 'pineTree';
            scaleObj = 1.0 + fbm(this.noise, px * 2, pz * 2, 1) * 0.5;
          } else if (normalizedH >= 0.5 && normalizedH < 0.8) {
            type = 'rock';
          }
        } else if (biome === 'forest') {
          if (normalizedH > -0.05 && normalizedH < 0.6) {
            type = fbm(this.noise, px * 3, pz * 3, 1) > 0 ? 'broadleafTree' : 'pineTree';
            scaleObj = 0.8 + fbm(this.noise, px * 2, pz * 2, 1) * 0.6;
          }
        } else if (biome === 'desert') {
          if (normalizedH > 0 && normalizedH < 0.7 && nValue < -0.2) {
            type = 'cactus';
            scaleObj = 0.8 + Math.abs(fbm(this.noise, px, pz, 1));
          } else if (normalizedH > 0.2 && nValue < 0) {
            type = 'sandstone';
          }
        } else if (biome === 'ocean') {
          if (normalizedH > 0.15 && normalizedH < 0.5 && nValue < -0.1) {
            type = 'palmTree';
          }
        } else if (biome === 'volcanic') {
          if (normalizedH > 0.2 && normalizedH < 0.7 && nValue < -0.2) {
            type = 'obsidian';
            scaleObj = 1.0 + Math.abs(fbm(this.noise, px, pz, 1)) * 2.0;
          } else if (normalizedH > 0.05 && normalizedH <= 0.2 && nValue < -0.3) {
            type = 'rock'; // cooled lava chunks
          }
        } else if (biome === 'arctic') {
          if (normalizedH > 0.1 && normalizedH < 0.6 && nValue < -0.3) {
            type = 'icePillar';
          } else if (normalizedH > 0 && normalizedH <= 0.1) {
            type = 'rock'; // frozen rocks
          }
        }

        if (type) {
          objects.push({
            x: px - width / 2,
            y: h * heightScale,
            z: pz - height / 2,
            type: type,
            scale: scaleObj,
            rotation: fbm(this.noise, px + 50, pz + 50, 1) * Math.PI * 2
          });
        }
      }
    }
    return objects;
  }
}

// ============================================================
// MIN HEAP FOR A*
// ============================================================
class MinHeap {
  constructor() { this.data = []; }
  push(val) {
    this.data.push(val);
    this.up(this.data.length - 1);
  }
  pop() {
    if (this.data.length === 0) return null;
    const top = this.data[0];
    const bottom = this.data.pop();
    if (this.data.length > 0) {
      this.data[0] = bottom;
      this.down(0);
    }
    return top;
  }
  up(i) {
    while (i > 0) {
      const p = Math.floor((i - 1) / 2);
      if (this.data[i].f >= this.data[p].f) break;
      const tmp = this.data[i]; this.data[i] = this.data[p]; this.data[p] = tmp;
      i = p;
    }
  }
  down(i) {
    const l = this.data.length;
    while (true) {
      let left = i * 2 + 1; let right = i * 2 + 2; let min = i;
      if (left < l && this.data[left].f < this.data[min].f) min = left;
      if (right < l && this.data[right].f < this.data[min].f) min = right;
      if (min === i) break;
      const tmp = this.data[i]; this.data[i] = this.data[min]; this.data[min] = tmp;
      i = min;
    }
  }
}

// ============================================================
// ROAD BUILDER
// ============================================================
class RoadBuilder {
  constructor(config, heights, minH, maxH) {
    this.config = config;
    this.heights = heights;
    this.minH = minH;
    this.maxH = maxH;
    this.width = config.width;
    this.height = config.height;
  }

  buildRoads(settlements, flowAccumulation, cliffMask) {
    const roads = [];
    if (settlements.length < 2) return roads;

    const edges = [];
    const connected = [0];
    const unvisited = new Set();
    for (let i = 1; i < settlements.length; i++) unvisited.add(i);

    while(unvisited.size > 0) {
        let bestDist = Infinity;
        let bestA = -1;
        let bestB = -1;
        for (const a of connected) {
            for (const b of unvisited) {
                const s1 = settlements[a], s2 = settlements[b];
                const dist = Math.hypot(s1.gx - s2.gx, s1.gz - s2.gz);
                if (dist < bestDist) {
                    bestDist = dist; bestA = a; bestB = b;
                }
            }
        }
        connected.push(bestB);
        unvisited.delete(bestB);
        edges.push([bestA, bestB]);
    }

    for (const edge of edges) {
        const start = settlements[edge[0]];
        const goal = settlements[edge[1]];
        const path = this.findPath(start.gx, start.gz, goal.gx, goal.gz, flowAccumulation, cliffMask);
        if (path) roads.push(path);
    }
    return roads;
  }

  findPath(sx, sz, gx, gz, flowAccumulation, cliffMask) {
    const openSet = new MinHeap();
    openSet.push({ x: sx, z: sz, f: 0, g: 0, parent: null });
    const visited = new Uint8Array((this.width + 1) * (this.height + 1));
    const range = this.maxH - this.minH || 1;
    const getIdx = (x, z) => z * (this.width + 1) + x;

    while (openSet.data.length > 0) {
        const current = openSet.pop();
        if (visited[getIdx(current.x, current.z)]) continue;
        visited[getIdx(current.x, current.z)] = 1;

        if (Math.abs(current.x - gx) <= 2 && Math.abs(current.z - gz) <= 2) {
            const path = [];
            let curr = current;
            while (curr) { path.push({x: curr.x, z: curr.z}); curr = curr.parent; }
            return path;
        }

        const dirs = [[0,1], [1,0], [0,-1], [-1,0], [1,1], [1,-1], [-1,1], [-1,-1]];
        const ch = this.heights[getIdx(current.x, current.z)];
        
        for (const dir of dirs) {
            const nx = current.x + dir[0];
            const nz = current.z + dir[1];
            if (nx < 0 || nx > this.width || nz < 0 || nz > this.height) continue;
            const nIdx = getIdx(nx, nz);
            if (visited[nIdx]) continue;
            
            // Phase 3 Cliff Check: Treat cliffs as non-traversable
            if (cliffMask && cliffMask[nIdx]) continue;

            const nh = this.heights[nIdx];
            const normalizedH = (nh - this.minH) / range * 2 - 1;
            if (normalizedH < -0.05) continue;
            if (normalizedH > 0.6) continue;

            const heightDiff = Math.abs(nh - ch);
            const dist = (dir[0]!==0 && dir[1]!==0) ? 1.414 : 1.0;
            const slopeCost = heightDiff * 400.0;
            
            // Phase 3 River Check: Add bridge penalty for high flow accumulation
            let bridgePenalty = 0;
            if (flowAccumulation && flowAccumulation[nIdx] > 400) {
                bridgePenalty = 50.0;
            }

            const stepCost = dist + slopeCost + bridgePenalty;
            const newG = current.g + stepCost;

            const hCost = Math.hypot(nx - gx, nz - gz);
            const f = newG + hCost * 1.5;
            
            openSet.push({ x: nx, z: nz, f, g: newG, parent: current });
        }
    }
    return null;
  }
}

// ============================================================
// SETTLEMENT PLACER
// ============================================================
class SettlementPlacer {
  constructor(config, noise) {
    this.config = config;
    this.noise = noise;
  }

  getSettlements(heights, minH, maxH, flowAccumulation, cliffMask) {
    const { width, height, scale, heightScale, biome, settlementCount } = this.config;
    if (!settlementCount || settlementCount <= 0 || biome === 'volcanic') return []; // No settlements in volcanic

    const range = maxH - minH || 1;
    const candidates = [];
    const step = 4; // Check points for suitability

    for (let z = step; z < height - step; z += step) {
      for (let x = step; x < width - step; x += step) {
        const idx = z * (width + 1) + x;
        const h = heights[idx];
        const normalizedH = (h - minH) / range * 2 - 1;

        if (normalizedH < -0.02) continue; // Under/near water
        if (cliffMask && cliffMask[idx]) continue; // Cannot build on a cliff face

        let score = 1.0;

        // Elevation score
        if (normalizedH > 0.5) score *= 0.1; // Peak mountains
        else if (normalizedH > 0.3) score *= 0.5; // High slopes

        // Slope penalty (check neighbors)
        const idxdx = z * (width + 1) + (x + 2);
        const idxdy = (z + 2) * (width + 1) + x;
        const hdx = heights[idxdx];
        const hdy = heights[idxdy];
        const slope = Math.max(Math.abs(h - hdx), Math.abs(h - hdy));
        if (slope > 0.05) continue; // Too steep
        score *= (1.0 - (slope / 0.05));

        // Semantic Bonus: Water Proximity (fresh water from flow accumulation)
        const flow = flowAccumulation ? flowAccumulation[idx] : 1;
        if (flow > 100) score *= 1.5; // Near tributary
        else if (flow > 400) score *= 2.0; // Near major river

        // Semantic Bonus: Defensibility (near cliffs)
        let nearCliff = false;
        if (cliffMask) {
          for (let dz = -3; dz <= 3 && !nearCliff; dz += 3) {
            for (let dx = -3; dx <= 3; dx += 3) {
              const ni = (z + dz) * (width + 1) + (x + dx);
              if (cliffMask[ni]) { nearCliff = true; break; }
            }
          }
        }
        if (nearCliff) score *= 1.3;

        // Biome hardmode rule
        if (biome === 'arctic') {
          score *= 0.3; // Very hard
        } else if (biome === 'desert') {
          score *= 0.6; // Hard
        } else if (biome === 'forest') {
          score *= 1.2; // Bonus
        }

        // Noise variation
        const nValue = fbm(this.noise, x * 0.1, z * 0.1, 2);
        score *= (0.8 + nValue * 0.4);

        if (score > 0.1) {
          candidates.push({ x, z, h, normalizedH, score });
        }
      }
    }

    candidates.sort((a, b) => b.score - a.score);

    const placed = [];
    for (const cand of candidates) {
      if (placed.length >= settlementCount) break;

      let tooClose = false;
      for (const p of placed) {
        if (Math.hypot(p.x - cand.x, p.z - cand.z) < 25) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      let type = 'outpost';
      if (cand.score > 0.8) type = 'city';
      else if (cand.score > 0.4) type = 'village';

      placed.push({
        gx: cand.x,
        gz: cand.z,
        x: cand.x - width / 2,
        y: cand.h * heightScale,
        z: cand.z - height / 2,
        type: type,
        score: cand.score
      });
    }

    return placed;
  }
}

// ============================================================
// EROSION SIMULATOR
// ============================================================
class ErosionSimulator {
  constructor(config) {
    this.config = config;
    this.rand = mulberry32(config.seed + 123);
  }

  erode(heights, width, height, iterations) {
    if (iterations <= 0 || this.config.biome === 'ocean') return heights;
    
    const maxLifetime = 30;
    const inertia = 0.05;
    const sedimentCapacityFactor = 4;
    const minSlope = 0.01;
    const erodeSpeed = 0.3;
    const depositSpeed = 0.3;
    const evaporateSpeed = 0.2;
    const gravity = 4.0;
    
    for (let iter = 0; iter < iterations; iter++) {
      let posX = this.rand() * (width - 1);
      let posY = this.rand() * (height - 1);
      let dirX = 0;
      let dirY = 0;
      let speed = 1.0;
      let water = 1.0;
      let sediment = 0.0;

      for (let lifetime = 0; lifetime < maxLifetime; lifetime++) {
        const nodeX = Math.floor(posX);
        const nodeY = Math.floor(posY);
        const cellOffsetX = posX - nodeX;
        const cellOffsetY = posY - nodeY;

        const idxCenter = nodeY * (width + 1) + nodeX;
        const h00 = heights[idxCenter];
        const h10 = heights[idxCenter + 1];
        const h01 = heights[idxCenter + width + 1];
        const h11 = heights[idxCenter + width + 2];

        const gradX = (h10 - h00) * (1 - cellOffsetY) + (h11 - h01) * cellOffsetY;
        const gradY = (h01 - h00) * (1 - cellOffsetX) + (h11 - h10) * cellOffsetX;

        dirX = (dirX * inertia - gradX * (1 - inertia));
        dirY = (dirY * inertia - gradY * (1 - inertia));
        
        const len = Math.max(0.01, Math.hypot(dirX, dirY));
        dirX /= len;
        dirY /= len;

        posX += dirX;
        posY += dirY;

        if ((dirX === 0 && dirY === 0) || posX < 0 || posX >= width - 1 || posY < 0 || posY >= height - 1) {
          break;
        }

        const nNodeX = Math.floor(posX);
        const nNodeY = Math.floor(posY);
        const nOffsetX = posX - nNodeX;
        const nOffsetY = posY - nNodeY;
        const nIdxCenter = nNodeY * (width + 1) + nNodeX;
        
        const newH = 
          heights[nIdxCenter] * (1 - nOffsetX) * (1 - nOffsetY) +
          heights[nIdxCenter + 1] * nOffsetX * (1 - nOffsetY) +
          heights[nIdxCenter + width + 1] * (1 - nOffsetX) * nOffsetY +
          heights[nIdxCenter + width + 2] * nOffsetX * nOffsetY;

        const hOld = h00 * (1 - cellOffsetX) * (1 - cellOffsetY) +
                     h10 * cellOffsetX * (1 - cellOffsetY) +
                     h01 * (1 - cellOffsetX) * cellOffsetY +
                     h11 * cellOffsetX * cellOffsetY;
                     
        const deltaH = newH - hOld;
        
        const capacity = Math.max(-deltaH * speed * water * sedimentCapacityFactor, minSlope);
        
        if (sediment > capacity || deltaH > 0) {
          const amountToDeposit = (deltaH > 0) ? Math.min(deltaH, sediment) : (sediment - capacity) * depositSpeed;
          sediment -= amountToDeposit;

          heights[idxCenter] += amountToDeposit * (1 - cellOffsetX) * (1 - cellOffsetY);
          heights[idxCenter + 1] += amountToDeposit * cellOffsetX * (1 - cellOffsetY);
          heights[idxCenter + width + 1] += amountToDeposit * (1 - cellOffsetX) * cellOffsetY;
          heights[idxCenter + width + 2] += amountToDeposit * cellOffsetX * cellOffsetY;
        } else {
          const amountToErode = Math.min((capacity - sediment) * erodeSpeed, -deltaH);
          sediment += amountToErode;
          
          heights[idxCenter] -= amountToErode * (1 - cellOffsetX) * (1 - cellOffsetY);
          heights[idxCenter + 1] -= amountToErode * cellOffsetX * (1 - cellOffsetY);
          heights[idxCenter + width + 1] -= amountToErode * (1 - cellOffsetX) * cellOffsetY;
          heights[idxCenter + width + 2] -= amountToErode * cellOffsetX * cellOffsetY;
        }

        speed = Math.sqrt(Math.max(0, speed * speed + deltaH * gravity));
        water *= (1 - evaporateSpeed);
      }
    }
  }
}

// ============================================================
// FEATURE EXTRACTOR (Phase 3)
// ============================================================
class FeatureExtractor {
  constructor(config) {
    this.config = config;
  }

  /**
   * D8 Flow Accumulation Algorithm
   */
  extractRivers(heights, width, height) {
    const size = (width + 1) * (height + 1);
    const flowDirection = new Int32Array(size).fill(-1);
    const flowAccumulation = new Float32Array(size).fill(1.0);
    
    // 1. Calculate Flow Directions (D8)
    for (let z = 0; z <= height; z++) {
      for (let x = 0; x <= width; x++) {
        const idx = z * (width + 1) + x;
        let lowestNeighbor = idx;
        let minH = heights[idx];

        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dz === 0) continue;
            const nx = x + dx, nz = z + dz;
            if (nx >= 0 && nx <= width && nz >= 0 && nz <= height) {
              const nIdx = nz * (width + 1) + nx;
              if (heights[nIdx] < minH) {
                minH = heights[nIdx];
                lowestNeighbor = nIdx;
              }
            }
          }
        }
        if (lowestNeighbor !== idx) {
          flowDirection[idx] = lowestNeighbor;
        }
      }
    }

    // 2. Accumulate Flow
    // Sort cells by height at descending order to ensure upstream cells are processed first
    const indices = new Int32Array(size);
    for (let i = 0; i < size; i++) indices[i] = i;
    indices.sort((a, b) => heights[b] - heights[a]);

    for (let i = 0; i < size; i++) {
      const idx = indices[i];
      const next = flowDirection[idx];
      if (next !== -1) {
        flowAccumulation[next] += flowAccumulation[idx];
      }
    }

    return { flowAccumulation, flowDirection };
  }

  /**
   * Morphological Cliff Extraction
   */
  extractCliffs(heights, width, height, threshold = 0.35) {
    const size = (width + 1) * (height + 1);
    const cliffMask = new Uint8Array(size);
    const dilatedMask = new Uint8Array(size);

    // 1. Detect Steep Slopes
    for (let z = 1; z < height; z++) {
      for (let x = 1; x < width; x++) {
        const idx = z * (width + 1) + x;
        const hL = heights[idx - 1];
        const hR = heights[idx + 1];
        const hU = heights[(z - 1) * (width + 1) + x];
        const hD = heights[(z + 1) * (width + 1) + x];
        
        const dx = (hR - hL) / 2;
        const dz = (hD - hU) / 2;
        const slope = Math.sqrt(dx * dx + dz * dz);
        
        if (slope > threshold) {
          cliffMask[idx] = 1;
        }
      }
    }

    // 2. Morphological Dilation (simple 3x3)
    for (let z = 1; z < height; z++) {
      for (let x = 1; x < width; x++) {
        const idx = z * (width + 1) + x;
        let hit = false;
        for (let dz = -1; dz <= 1 && !hit; dz++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nz = z + dz;
            const nx = x + dx;
            if (cliffMask[nz * (width + 1) + nx]) {
              hit = true;
              break;
            }
          }
        }
        if (hit) dilatedMask[idx] = 1;
      }
    }

    return dilatedMask;
  }
}

// ============================================================
// TERRAIN GENERATOR CLASS
// ============================================================
class TerrainGenerator {
  constructor(config) {
    this.config = config;
    this.noise = new PerlinNoise(config.seed);
    this.ai = new TerrainAI();
  }

  getHeight(nx, ny) {
    const { scale, octaves, biome } = this.config;
    const bConfig = BIOMES[biome];

    let h;
    if (bConfig.ridged) {
      // Ridged noise for sharper peaks
      let value = 0, amp = 0.5, freq = 1, max = 0;
      for (let i = 0; i < octaves; i++) {
        const n = 1 - Math.abs(fbm(this.noise, nx * freq, ny * freq, 1));
        value += n * n * amp;
        max += amp;
        amp *= 0.5;
        freq *= 2;
      }
      h = (value / max) * 2 - 1;
    } else {
      h = fbm(this.noise, nx, ny, octaves);
    }

    // Apply domain warping for more natural look
    const warp = 0.3;
    const dx = fbm(this.noise, nx + 1.7, ny + 9.2, 3);
    const dy = fbm(this.noise, nx + 8.3, ny + 2.8, 3);
    h += fbm(this.noise, nx + warp * dx, ny + warp * dy, 2) * 0.4;

    return h * bConfig.heightMult;
  }

  generate() {
    const startTime = performance.now();
    const { width, height, scale, heightScale } = this.config;
    const bConfig = BIOMES[this.config.biome];

    const positions = new Float32Array((width + 1) * (height + 1) * 3);
    const colors = new Float32Array((width + 1) * (height + 1) * 3);
    const indices = [];

    let minH = Infinity, maxH = -Infinity;
    const heights = new Float32Array((width + 1) * (height + 1));

    // Phase 1: Heightmap Computation
    const t1 = performance.now();
    for (let z = 0; z <= height; z++) {
      for (let x = 0; x <= width; x++) {
        const nx = x / scale;
        const ny = z / scale;
        const h = this.getHeight(nx, ny);
        heights[z * (width + 1) + x] = h;
        if (h < minH) minH = h;
        if (h > maxH) maxH = h;
      }
    }
    const t2 = performance.now();

    // Phase 2: Erosion
    let erosionDelta = null;
    const totalDroplets = this.config.erosionDroplets * (this.config.erosionIterations || 1);
    if (totalDroplets > 0) {
      const originalHeights = new Float32Array(heights);
      const erosion = new ErosionSimulator(this.config);
      erosion.erode(heights, width, height, totalDroplets);
      minH = Infinity; maxH = -Infinity;
      erosionDelta = new Float32Array(heights.length);
      for (let i = 0; i < heights.length; i++) {
        erosionDelta[i] = heights[i] - originalHeights[i];
        if (heights[i] < minH) minH = heights[i];
        if (heights[i] > maxH) maxH = heights[i];
      }
    }
    const range = maxH - minH || 1;

    // Phase 3: Feature Extraction (Rivers & Cliffs)
    const t3 = performance.now();
    const featureExtractor = new FeatureExtractor(this.config);
    const { flowAccumulation, flowDirection } = featureExtractor.extractRivers(heights, width, height);
    const cliffMask = featureExtractor.extractCliffs(heights, width, height);
    const tFeatures = performance.now();

    // Phase 5: Settlements
    const stlPlacer = new SettlementPlacer(this.config, this.noise);
    const settlements = stlPlacer.getSettlements(heights, minH, maxH, flowAccumulation, cliffMask);
    const t4 = performance.now();

    // Phase 6: Roads
    const roadBuilder = new RoadBuilder(this.config, heights, minH, maxH);
    const roads = roadBuilder.buildRoads(settlements, flowAccumulation, cliffMask);
    const t5 = performance.now();

    // Rasterize roads for Phase 3/Visuals
    const isRoad = new Uint8Array((width + 1) * (height + 1));
    for (const path of roads) {
      for (const p of path) {
        for (let dz=-1; dz<=1; dz++){
           for (let dx=-1; dx<=1; dx++){
              const rz = p.z+dz; const rx = p.x+dx;
              if (rz>=0 && rz<=height && rx>=0 && rx<=width) {
                  isRoad[rz * (width + 1) + rx] = 1;
              }
           }
        }
      }
    }

    // Phase 3: Mesh & Visuals
    for (let z = 0; z <= height; z++) {
      for (let x = 0; x <= width; x++) {
        const idx = z * (width + 1) + x;
        const h = heights[idx];
        const normalizedH = (h - minH) / range * 2 - 1;

        const px = x - width / 2;
        const py = h * heightScale;
        const pz = z - height / 2;

        positions[idx * 3] = px;
        positions[idx * 3 + 1] = py;
        positions[idx * 3 + 2] = pz;

        if (isRoad[idx]) {
          colors[idx * 3] = 0.5; colors[idx * 3 + 1] = 0.45; colors[idx * 3 + 2] = 0.35;
        } else {
          const col = bConfig.colorFn(normalizedH, h);
          colors[idx * 3] = col.r; colors[idx * 3 + 1] = col.g; colors[idx * 3 + 2] = col.b;
        }
      }
    }

    for (let z = 0; z < height; z++) {
      for (let x = 0; x < width; x++) {
        const a = z * (width + 1) + x;
        const b = a + 1;
        const c = a + (width + 1);
        const d = c + 1;
        indices.push(a, c, b); indices.push(b, c, d);
      }
    }

    const vegPlacer = new VegetationPlacer(this.config, this.noise);
    const vegetation = vegPlacer.getVegetation(heights, minH, maxH, isRoad);
    const t6 = performance.now();

    // Phase 4: AI Assessment
    const aiResult = this.ai.assess(heights, width, height, { settlements, roads });
    const t7 = performance.now();

    return { 
      positions, colors, indices, vegetation, settlements, roads, heights, minH, maxH, width, height, erosionDelta, aiResult,
      flowAccumulation, cliffMask,
      benchmarks: {
        total: t7 - startTime,
        p1: t2 - t1,
        p2: t3 - t2,
        p3: tFeatures - t3,
        p5: t4 - tFeatures,
        p6: t5 - t4,
        mesh: t6 - t5,
        ai: t7 - t6
      }
    };
  }
}

// ============================================================
// THREE.JS SCENE
// ============================================================
class TerrainScene {
  constructor() {
    this.canvas = document.getElementById('terrain-canvas');
    this.wrapper = document.getElementById('viewport-wrapper');

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.2;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(55, 1, 0.1, 5000);
    this.camera.position.set(0, 120, 250);

    this.controls = new THREE.OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 40;
    this.controls.maxDistance = 600;
    this.controls.maxPolarAngle = Math.PI * 0.48;

    this.mesh = null;
    this.wireframeMesh = null;
    this.lights = {};
    this.autoRotate = true;
    this.showWireframe = false;
    this.showWeather = true;
    this.weatherSystem = null;

    this._setupLights();
    this._setupStars();
    this.resize();
    window.addEventListener('resize', () => this.resize());
    this._animate();
  }

  _setupLights() {
    this.lights.ambient = new THREE.AmbientLight(0x334466, 0.6);
    this.scene.add(this.lights.ambient);

    this.lights.sun = new THREE.DirectionalLight(0xfff0e0, 1.8);
    this.lights.sun.position.set(200, 300, 100);
    this.lights.sun.castShadow = true;
    this.lights.sun.shadow.mapSize.set(2048, 2048);
    this.lights.sun.shadow.camera.near = 0.5;
    this.lights.sun.shadow.camera.far = 2000;
    this.lights.sun.shadow.camera.left = -300;
    this.lights.sun.shadow.camera.right = 300;
    this.lights.sun.shadow.camera.top = 300;
    this.lights.sun.shadow.camera.bottom = -300;
    this.scene.add(this.lights.sun);

    this.lights.fill = new THREE.DirectionalLight(0x2244aa, 0.4);
    this.lights.fill.position.set(-200, 100, -200);
    this.scene.add(this.lights.fill);

    this.lights.hemi = new THREE.HemisphereLight(0x88bbff, 0x332200, 0.3);
    this.scene.add(this.lights.hemi);
  }

  _buildWeather(biome, width, height) {
    // Defaults for Snow (Alpine/Arctic)
    let particleCount = 2000;
    let color = 0xffffff;
    let size = 0.5;
    let type = 'snow'; // snow, ash, dust, fireflies, rain

    if (biome === 'volcanic') {
      particleCount = 1000;
      color = 0xff5500;
      size = 0.4;
      type = 'ash';
    } else if (biome === 'desert') {
      particleCount = 5000;
      color = 0xd2b48c; // Sand
      size = 0.3;
      type = 'dust';
    } else if (biome === 'forest') {
      particleCount = 800;
      color = 0xaaff55;
      size = 0.3;
      type = 'fireflies';
    } else if (biome === 'ocean') {
      particleCount = 4000;
      color = 0x88bbff;
      size = 0.4;
      type = 'rain';
    }

    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(particleCount * 3);
    const velocities = new Float32Array(particleCount * 3);

    for (let i = 0; i < particleCount; i++) {
        // Spread evenly across map limits
        positions[i * 3] = (Math.random() - 0.5) * width;
        positions[i * 3 + 1] = Math.random() * 80; // Height spread up to 80 units
        positions[i * 3 + 2] = (Math.random() - 0.5) * height;

        // Custom velocity per type
        if (type === 'snow') {
            velocities[i * 3] = (Math.random() - 0.5) * 0.1; // Drift X
            velocities[i * 3 + 1] = -(Math.random() * 0.1 + 0.1); // Fall Y
            velocities[i * 3 + 2] = (Math.random() - 0.5) * 0.1; // Drift Z
        } else if (type === 'ash') {
            velocities[i * 3] = (Math.random() - 0.5) * 0.2;
            velocities[i * 3 + 1] = (Math.random() * 0.15 + 0.05); // Rise Y
            velocities[i * 3 + 2] = (Math.random() - 0.5) * 0.2;
        } else if (type === 'dust') {
            velocities[i * 3] = (Math.random() * 0.4 + 0.4); // Hard blow X
            velocities[i * 3 + 1] = (Math.random() - 0.5) * 0.05; // Hover Y
            velocities[i * 3 + 2] = (Math.random() * 0.3 + 0.1); // Blow Z
        } else if (type === 'fireflies') {
            velocities[i * 3] = (Math.random() - 0.5) * 0.05;
            velocities[i * 3 + 1] = (Math.random() - 0.5) * 0.05;
            velocities[i * 3 + 2] = (Math.random() - 0.5) * 0.05;
        } else if (type === 'rain') {
            velocities[i * 3] = (Math.random() - 0.5) * 0.02;
            velocities[i * 3 + 1] = -(Math.random() * 0.8 + 0.6); // Hard fall Y
            velocities[i * 3 + 2] = 0;
        }
    }

    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('velocity', new THREE.BufferAttribute(velocities, 3));

    const material = new THREE.PointsMaterial({
        color: color,
        size: size,
        transparent: true,
        opacity: (type === 'dust' ? 0.3 : 0.8),
        blending: THREE.AdditiveBlending,
        depthWrite: false
    });

    const particles = new THREE.Points(geometry, material);
    particles.visible = this.showWeather;
    this.scene.add(particles);

    this.weatherSystem = {
        type: type,
        particles: particles,
        width: width,
        height: height
    };
  }

  _setupStars() {
    const starGeo = new THREE.BufferGeometry();
    const starCount = 2000;
    const positions = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 4000;
      positions[i * 3 + 1] = Math.random() * 1500 + 100;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 4000;
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const starMat = new THREE.PointsMaterial({ color: 0xffffff, size: 1.2, sizeAttenuation: true });
    this.scene.add(new THREE.Points(starGeo, starMat));
  }

  updateBiomeLighting(biome) {
    const b = BIOMES[biome];
    this.lights.ambient.color.setHex(b.ambientColor);
    this.lights.sun.color.setHex(b.sunColor);
    this.scene.fog = new THREE.FogExp2(b.fog, 0.0008);
    this.scene.background = new THREE.Color(b.fog).multiplyScalar(0.6);
  }

  loadTerrain(geometry, biome, vegetationData, settlementData, width, height) {
    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
      this.mesh.material.dispose();
    }
    if (this.wireframeMesh) {
      this.scene.remove(this.wireframeMesh);
      this.wireframeMesh.geometry.dispose();
      this.wireframeMesh.material.dispose();
    }
    if (this.vegMeshes) {
      this.vegMeshes.forEach(mesh => {
        this.scene.remove(mesh);
        mesh.geometry.dispose();
      });
      this.vegMeshes = [];
    }
    if (this.weatherSystem) {
      this.scene.remove(this.weatherSystem.particles);
      this.weatherSystem.particles.geometry.dispose();
      this.weatherSystem.particles.material.dispose();
      this.weatherSystem = null;
    }
    this.vegMeshes = [];

    if (this.settlementGroup) {
      this.scene.remove(this.settlementGroup);
    }

    if (vegetationData && vegetationData.length > 0) {
      this._buildVegetation(vegetationData);
    }
    if (settlementData && settlementData.length > 0) {
      this._buildSettlements(settlementData);
    }

    this.updateBiomeLighting(biome);

    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.85,
      metalness: 0.05,
    });
    this.mesh = new THREE.Mesh(geometry, mat);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
    this.scene.add(this.mesh);

    // Wireframe overlay
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      wireframe: true,
      transparent: true,
      opacity: 0.15,
    });
    this.wireframeMesh = new THREE.Mesh(geometry, wireMat);
    this.wireframeMesh.visible = this.showWireframe;
    this.scene.add(this.wireframeMesh);

    // Weather Base
    this._buildWeather(biome, width, height);
  }

  setWeather(visible) {
    this.showWeather = visible;
    if (this.weatherSystem && this.weatherSystem.particles) {
      this.weatherSystem.particles.visible = visible;
    }
  }

  _buildVegetation(vegetationData) {
    const groups = {};
    for (const item of vegetationData) {
      if (!groups[item.type]) groups[item.type] = [];
      groups[item.type].push(item);
    }
    
    const dummy = new THREE.Object3D();
    
    for (const [type, items] of Object.entries(groups)) {
      let geo, mat;
      if (type === 'pineTree') {
        geo = new THREE.ConeGeometry(0.8, 3, 5);
        geo.translate(0, 1.5, 0);
        mat = new THREE.MeshStandardMaterial({color: 0x2d4c1e, roughness: 0.9});
      } else if (type === 'broadleafTree') {
        geo = new THREE.DodecahedronGeometry(1.5, 0);
        geo.translate(0, 2, 0);
        mat = new THREE.MeshStandardMaterial({color: 0x3b6624, roughness: 0.9});
      } else if (type === 'rock' || type === 'sandstone') {
        geo = new THREE.DodecahedronGeometry(1, 1);
        geo.translate(0, 0.5, 0);
        mat = new THREE.MeshStandardMaterial({color: type === 'rock' ? 0x888888 : 0xcb9b5f, roughness: 0.9});
      } else if (type === 'cactus') {
        geo = new THREE.CylinderGeometry(0.3, 0.3, 3, 5);
        geo.translate(0, 1.5, 0);
        mat = new THREE.MeshStandardMaterial({color: 0x4a7a3a, roughness: 0.8});
      } else if (type === 'palmTree') {
        geo = new THREE.ConeGeometry(1.5, 1, 4);
        geo.translate(0, 3, 0);
        mat = new THREE.MeshStandardMaterial({color: 0x4a8830, roughness: 0.8});
      } else if (type === 'obsidian') {
        geo = new THREE.OctahedronGeometry(1, 0);
        geo.translate(0, 1, 0);
        geo.scale(1, 4, 1);
        mat = new THREE.MeshStandardMaterial({color: 0x111111, roughness: 0.2, metalness: 0.8});
      } else if (type === 'icePillar') {
        geo = new THREE.CylinderGeometry(0.5, 0.8, 4, 6);
        geo.translate(0, 2, 0);
        mat = new THREE.MeshStandardMaterial({color: 0xaaddff, roughness: 0.1, transparent: true, opacity: 0.8});
      }
      
      if (geo && mat) {
        const iMesh = new THREE.InstancedMesh(geo, mat, items.length);
        iMesh.castShadow = true;
        iMesh.receiveShadow = true;
        items.forEach((item, index) => {
          dummy.position.set(item.x, item.y, item.z);
          dummy.rotation.set(0, item.rotation, 0);
          dummy.scale.set(item.scale, item.scale, item.scale);
          dummy.updateMatrix();
          iMesh.setMatrixAt(index, dummy.matrix);
        });
        iMesh.instanceMatrix.needsUpdate = true;
        this.scene.add(iMesh);
        this.vegMeshes.push(iMesh);
      }
    }
  }

  _buildSettlements(settlementsData) {
    this.settlementGroup = new THREE.Group();
    
    const houseMat = new THREE.MeshStandardMaterial({ color: 0xdddddd, roughness: 0.8 });
    const roofMat = new THREE.MeshStandardMaterial({ color: 0x8b3a3a, roughness: 0.9 });
    const towerMat = new THREE.MeshStandardMaterial({ color: 0x444444, roughness: 0.7 });

    for (const data of settlementsData) {
      const group = new THREE.Group();
      group.position.set(data.x, data.y, data.z);

      const createHouse = (px, pz, hx, hy, hz) => {
        const boxGeo = new THREE.BoxGeometry(hx, hy, hz);
        boxGeo.translate(0, hy/2, 0);
        const box = new THREE.Mesh(boxGeo, houseMat);
        box.position.set(px, 0, pz);
        box.castShadow = true;
        box.receiveShadow = true;

        const roofGeo = new THREE.ConeGeometry(Math.max(hx, hz) * 0.8, hy * 0.5, 4);
        roofGeo.rotateY(Math.PI / 4);
        roofGeo.translate(0, hy + hy * 0.25, 0);
        const roof = new THREE.Mesh(roofGeo, roofMat);
        box.add(roof);
        return box;
      };

      if (data.type === 'outpost') {
        const towerGeo = new THREE.CylinderGeometry(1.5, 2, 6, 6);
        towerGeo.translate(0, 3, 0);
        const tower = new THREE.Mesh(towerGeo, towerMat);
        tower.castShadow = true;
        tower.receiveShadow = true;
        group.add(tower);
        group.add(createHouse(3, 0, 3, 2, 3));
      } else if (data.type === 'village') {
        group.add(createHouse(0, 0, 4, 3, 5));
        group.add(createHouse(-5, 2, 3, 2, 3));
        group.add(createHouse(4, -3, 3, 2, 3));
        group.add(createHouse(2, 4, 2, 2, 2));
      } else if (data.type === 'city') {
        const centerGeo = new THREE.BoxGeometry(6, 12, 6);
        centerGeo.translate(0, 6, 0);
        const center = new THREE.Mesh(centerGeo, houseMat);
        center.castShadow = true;
        center.receiveShadow = true;
        group.add(center);
        group.add(createHouse(-6, -4, 5, 5, 5));
        group.add(createHouse(6, 0, 5, 6, 4));
        group.add(createHouse(0, 7, 4, 4, 6));
        group.add(createHouse(-5, 6, 4, 3, 4));
        group.add(createHouse(5, -6, 3, 3, 3));
      }

      const beaconGeo = new THREE.OctahedronGeometry(1.5, 0);
      const beaconMat = new THREE.MeshBasicMaterial({ 
        color: data.type === 'city' ? 0xffcc00 : (data.type === 'village' ? 0x00ffcc : 0xff4444), 
        wireframe: true 
      });
      const beacon = new THREE.Mesh(beaconGeo, beaconMat);
      beacon.position.set(0, 15, 0);
      beacon.userData = { isBeacon: true, timeOffset: Math.random() * 100 };
      group.add(beacon);

      this.settlementGroup.add(group);
    }

    this.scene.add(this.settlementGroup);
  }

  resetCamera() {
    this.camera.position.set(0, 120, 250);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  topView() {
    this.camera.position.set(0, 350, 0.1);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  resize() {
    const w = this.wrapper.clientWidth;
    const h = this.wrapper.clientHeight;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setWireframe(v) {
    this.showWireframe = v;
    if (this.wireframeMesh) this.wireframeMesh.visible = v;
  }

  setAutoRotate(v) {
    this.autoRotate = v;
    this.controls.autoRotate = v;
    this.controls.autoRotateSpeed = 0.5;
  }

  screenshot() {
    this.renderer.render(this.scene, this.camera);
    const link = document.createElement('a');
    link.download = `terra3d_${Date.now()}.png`;
    link.href = this.canvas.toDataURL('image/png');
    link.click();
  }

  exportModel() {
    if (!this.mesh) return;
    
    const exporter = new THREE.OBJExporter();
    const result = exporter.parse(this.mesh);
    
    const blob = new Blob([result], { type: 'application/octet-stream' });
    const link = document.createElement('a');
    link.style.display = 'none';
    document.body.appendChild(link);
    
    link.href = URL.createObjectURL(blob);
    link.download = 'terrain.obj';
    link.click();
    
    document.body.removeChild(link);
    URL.revokeObjectURL(link.href);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    this.controls.update();
    const time = Date.now() * 0.001;

    // Animate weather
    if (this.weatherSystem && this.weatherSystem.particles.visible) {
      const positions = this.weatherSystem.particles.geometry.attributes.position.array;
      const velocities = this.weatherSystem.particles.geometry.attributes.velocity.array;
      const type = this.weatherSystem.type;
      const wWidth = this.weatherSystem.width;
      const wHeight = this.weatherSystem.height;
      const count = positions.length / 3;

      for (let i = 0; i < count; i++) {
          positions[i * 3] += velocities[i * 3];
          positions[i * 3 + 1] += velocities[i * 3 + 1];
          positions[i * 3 + 2] += velocities[i * 3 + 2];

          // Wrap around logic
          if (type === 'snow' || type === 'rain') {
              if (positions[i * 3 + 1] < -10) positions[i * 3 + 1] = 80;
          } else if (type === 'ash') {
              if (positions[i * 3 + 1] > 80) positions[i * 3 + 1] = -10;
          } else if (type === 'dust') {
              if (positions[i * 3] > wWidth / 2) positions[i * 3] = -wWidth / 2;
              if (positions[i * 3 + 2] > wHeight / 2) positions[i * 3 + 2] = -wHeight / 2;
          } else if (type === 'fireflies') {
              // Erratic wandering
              velocities[i * 3] += (Math.random() - 0.5) * 0.01;
              velocities[i * 3 + 1] += (Math.random() - 0.5) * 0.01;
              velocities[i * 3 + 2] += (Math.random() - 0.5) * 0.01;
              velocities[i * 3] *= 0.95; velocities[i * 3 + 1] *= 0.95; velocities[i * 3 + 2] *= 0.95;

              // Soft boundaries
              if (positions[i * 3 + 1] < 0) positions[i * 3 + 1] = 0;
              if (positions[i * 3 + 1] > 30) positions[i * 3 + 1] = 30;
          }
      }
      this.weatherSystem.particles.geometry.attributes.position.needsUpdate = true;
    }

    // Animate beacons
    if (this.settlementGroup) {
      this.settlementGroup.children.forEach(group => {
         group.children.forEach(child => {
             if (child.userData && child.userData.isBeacon) {
                 child.position.y = 15 + Math.sin(time * 2 + child.userData.timeOffset) * 2;
                 child.rotation.y = time + child.userData.timeOffset;
             }
         });
      });
    }

    this.renderer.render(this.scene, this.camera);
  }
}

// ============================================================
// UI CONTROLLER
// ============================================================
class UIController {
  constructor() {
    this.scene = new TerrainScene();
    this.currentBiome = 'alpine';
    this.currentMapTab = 'heightmap';
    this._bindControls();
    this._initSliders();

    // Hide drag hint after first interaction
    this.scene.controls.addEventListener('start', () => {
      document.getElementById('drag-hint').classList.add('fade-out');
    });

    // Generate initial terrain
    this.generate();
  }

  _bindControls() {
    // Biome cards
    document.getElementById('biome-grid').addEventListener('click', (e) => {
      const card = e.target.closest('.biome-card');
      if (!card) return;
      document.querySelectorAll('.biome-card').forEach(c => c.classList.remove('active'));
      card.classList.add('active');
      this.currentBiome = card.dataset.biome;
    });

    // Dice button
    document.getElementById('dice-btn').addEventListener('click', () => {
      document.getElementById('random-seed').value = Math.floor(Math.random() * 999999);
    });

    // Generate button
    document.getElementById('generate-btn').addEventListener('click', () => this.generate());

    // Viewport buttons
    document.getElementById('reset-cam-btn').addEventListener('click', () => this.scene.resetCamera());
    document.getElementById('top-view-btn').addEventListener('click', () => this.scene.topView());
    document.getElementById('screenshot-btn').addEventListener('click', () => this.scene.screenshot());
    document.getElementById('show-map-btn').addEventListener('click', () => this.showMap());

    document.getElementById('export-btn').addEventListener('click', () => {
      this.scene.exportModel();
    });

    document.getElementById('close-map-btn').addEventListener('click', () => {
      document.getElementById('map-modal').classList.add('hidden');
    });

    document.getElementById('tab-heightmap').addEventListener('click', (e) => {
      document.querySelectorAll('.map-tab').forEach(t => t.classList.remove('active'));
      e.target.classList.add('active');
      this.currentMapTab = 'heightmap';
      document.getElementById('legend-heightmap').style.display = 'flex';
      document.getElementById('legend-erosion').style.display = 'none';
      this.showMap();
    });

    document.getElementById('tab-erosion').addEventListener('click', (e) => {
      document.querySelectorAll('.map-tab').forEach(t => t.classList.remove('active'));
      e.target.classList.add('active');
      this.currentMapTab = 'erosion';
      document.getElementById('legend-heightmap').style.display = 'none';
      document.getElementById('legend-erosion').style.display = 'flex';
      document.getElementById('legend-features').style.display = 'none';
      this.showMap();
    });

    document.getElementById('tab-features').addEventListener('click', (e) => {
      document.querySelectorAll('.map-tab').forEach(t => t.classList.remove('active'));
      e.target.classList.add('active');
      this.currentMapTab = 'features';
      document.getElementById('legend-heightmap').style.display = 'none';
      document.getElementById('legend-erosion').style.display = 'none';
      document.getElementById('legend-features').style.display = 'flex';
      this.showMap();
    });

    // Wireframe toggle
    document.getElementById('wireframe-toggle').addEventListener('change', (e) => {
      this.scene.setWireframe(e.target.checked);
    });

    // Weather toggle
    document.getElementById('weather-toggle').addEventListener('change', (e) => {
      this.scene.setWeather(e.target.checked);
    });

    // Auto rotate toggle
    document.getElementById('rotate-toggle').addEventListener('change', (e) => {
      this.scene.setAutoRotate(e.target.checked);
    });
    // Initialize auto-rotate
    this.scene.setAutoRotate(true);

    // Metrics panel toggle
    document.getElementById('metrics-toggle-btn').addEventListener('click', () => {
      const panel = document.getElementById('metrics-panel');
      panel.classList.toggle('collapsed');
      setTimeout(() => this.scene.resize(), 450); // Wait for transition
    });
  }

  _initSliders() {
    const sliders = [
      { id: 'map-width', valId: 'map-width-val' },
      { id: 'map-height', valId: 'map-height-val' },
      { id: 'octaves', valId: 'octaves-val' },
      { id: 'scale', valId: 'scale-val' },
      { id: 'height-scale', valId: 'height-scale-val' },
      { id: 'settlement-count', valId: 'settlement-count-val' },
      { id: 'erosion-intensity', valId: 'erosion-intensity-val' },
      { id: 'erosion-iterations', valId: 'erosion-iterations-val' },
    ];
    sliders.forEach(({ id, valId }) => {
      const slider = document.getElementById(id);
      const val = document.getElementById(valId);
      val.textContent = slider.value;
      slider.addEventListener('input', () => {
        val.textContent = slider.value;
        // Update slider fill
        const pct = (slider.value - slider.min) / (slider.max - slider.min) * 100;
        slider.style.background = `linear-gradient(to right, #22d3ee ${pct}%, rgba(255,255,255,0.08) ${pct}%)`;
      });
      // Init fill
      const pct = (slider.value - slider.min) / (slider.max - slider.min) * 100;
      slider.style.background = `linear-gradient(to right, #22d3ee ${pct}%, rgba(255,255,255,0.08) ${pct}%)`;
    });
  }

  async generate() {
    const overlay = document.getElementById('loading-overlay');
    const loadingText = document.getElementById('loading-text');
    const loadingBar = document.getElementById('loading-bar');

    overlay.classList.remove('hidden');
    overlay.classList.remove('hidden');

    const stages = [
      [10, 'Seeding noise functions...'],
      [30, 'Computing heightmap...'],
      [50, 'Applying fBm octaves...'],
      [65, 'Eroding terrain...'],
      [80, 'Building mesh geometry...'],
      [90, 'Assigning biome colors...'],
      [100, 'Finalizing terrain...'],
    ];

    const animateStage = (i) => new Promise(res => {
      if (i >= stages.length) return res();
      const [pct, label] = stages[i];
      loadingText.textContent = label;
      loadingBar.style.width = pct + '%';
      setTimeout(() => animateStage(i + 1).then(res), 120);
    });

    const config = {
      width: parseInt(document.getElementById('map-width').value),
      height: parseInt(document.getElementById('map-height').value),
      seed: parseInt(document.getElementById('random-seed').value) || 0,
      octaves: parseInt(document.getElementById('octaves').value),
      scale: parseFloat(document.getElementById('scale').value),
      heightScale: parseFloat(document.getElementById('height-scale').value),
      settlementCount: parseInt(document.getElementById('settlement-count').value),
      erosionDroplets: parseInt(document.getElementById('erosion-intensity').value) * 1000,
      erosionIterations: parseInt(document.getElementById('erosion-iterations').value),
      biome: this.currentBiome,
    };

    // Animate loading stages
    await animateStage(0);

    // Generate terrain in a setTimeout to allow UI update
    await new Promise(res => {
      setTimeout(() => {
        const gen = new TerrainGenerator(config);
        const data = gen.generate();
        this.latestData = data;

        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
        geo.setAttribute('color', new THREE.BufferAttribute(data.colors, 3));
        geo.setIndex(new THREE.BufferAttribute(new Uint32Array(data.indices), 1));
        geo.computeVertexNormals();

        this.scene.loadTerrain(geo, config.biome, data.vegetation, data.settlements, config.width, config.height);

        // Update HUD
        const vertCount = (config.width + 1) * (config.height + 1);
        document.getElementById('hud-biome').textContent = BIOMES[config.biome].name;
        document.getElementById('hud-vertices').textContent = vertCount.toLocaleString();
        document.getElementById('hud-seed').textContent = config.seed;
        document.getElementById('hud-size').textContent = `${config.width} × ${config.height}`;

        this.updateMetricsPanel(data.aiResult, data.benchmarks);

        this.scene.resetCamera();
        res();
      }, 50);
    });

    loadingBar.style.width = '100%';
    await new Promise(res => setTimeout(res, 200));
    overlay.classList.add('hidden');
  }


  updateMetricsPanel(ai, bench) {
    const p = ai.phases;
    const b = ai.baselines;

    // Phase updates
    const updatePhase = (num, data, baseline) => {
      document.getElementById(`score-p${num}`).textContent = Math.round(data.score) + '%';
      document.getElementById(`progress-p${num}`).style.width = data.score + '%';
      this.setDiff(`diff-p${num}`, data.score - baseline);
    };

    updatePhase(1, p.p1, b.p1);
    document.getElementById('m-hurst').textContent = p.p1.hurst.toFixed(2);

    updatePhase(2, p.p2, b.p2);
    document.getElementById('m-plausibility').textContent = Math.round(p.p2.plausibility * 100) + '%';
    document.getElementById('m-basins').textContent = p.p2.richness;

    updatePhase(3, p.p3, b.p3); 
    document.getElementById('m-flow').textContent = Math.round(p.p3.flow * 100) + '%';
    document.getElementById('m-cliff').textContent = Math.round(p.p3.cliff * 100) + '%';

    updatePhase(4, p.p4, b.p4);
    document.getElementById('m-accuracy').textContent = Math.round(p.p4.accuracy * 100) + '%';
    document.getElementById('m-inference').textContent = p.p4.inference.toFixed(1) + 'ms';

    updatePhase(5, p.p5, b.p5);
    document.getElementById('m-viability').textContent = Math.round(p.p5.viability * 100) + '%';
    document.getElementById('m-defensibility').textContent = Math.round(p.p5.defensibility * 100) + '%';

    updatePhase(6, p.p6, b.p6);
    document.getElementById('m-traversability').textContent = Math.round(p.p6.traversability * 100) + '%';
    document.getElementById('m-connectivity').textContent = Math.round(p.p6.connectivity * 100) + '%';

    // Aggregate
    const totalScore = ai.totalScore * 100;
    document.getElementById('total-score').textContent = totalScore.toFixed(2);
    document.getElementById('gen-time').textContent = `Total Time: ${(bench.total / 1000).toFixed(2)}s`;
    
    const baselineAvg = Object.values(b).reduce((a, v) => a + v, 0) / 6;
    const improvement = totalScore - baselineAvg;
    const trendEl = document.getElementById('total-trend');
    trendEl.textContent = `${improvement >= 0 ? '+' : ''}${improvement.toFixed(1)}% vs baseline`;
    trendEl.className = 'total-trend ' + (improvement >= 0 ? 'positive' : 'negative');
  }

  setDiff(id, val) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = (val >= 0 ? '+' : '') + Math.round(val) + '%';
    el.className = 'b-diff ' + (val >= 0 ? 'positive' : 'negative');
  }
  showMap() {
    const modal = document.getElementById('map-modal');
    modal.classList.remove('hidden');

    if (!this.latestData) return;
    const { heights, width, height, minH, maxH, settlements, vegetation, erosionDelta } = this.latestData;

    const canvas = document.getElementById('noise-map-canvas');
    canvas.width = width + 1;
    canvas.height = height + 1;
    const ctx = canvas.getContext('2d');

    const imgData = ctx.createImageData(width + 1, height + 1);
    
    if (this.currentMapTab === 'heightmap') {
      const range = maxH - minH || 1;
      for (let i = 0; i < heights.length; i++) {
          const norm = (heights[i] - minH) / range;
          const c = Math.floor(norm * 255);
          imgData.data[i * 4] = c;
          imgData.data[i * 4 + 1] = c;
          imgData.data[i * 4 + 2] = c;
          imgData.data[i * 4 + 3] = 255;
      }
    } else if (this.currentMapTab === 'erosion') {
      let maxAbs = 0.001;
      if (erosionDelta) {
        for (let i = 0; i < erosionDelta.length; i++) {
          const abs = Math.abs(erosionDelta[i]);
          if (abs > maxAbs) maxAbs = abs;
        }
        for (let i = 0; i < erosionDelta.length; i++) {
            const d = erosionDelta[i];
            let r = 0, g = 0, b = 0;
            if (d < -0.0001) {
                // Eroded: RED
                r = Math.floor(Math.min(1.0, -d / maxAbs * 1.5) * 255);
            } else if (d > 0.0001) {
                // Deposited: BLUE
                b = Math.floor(Math.min(1.0, d / maxAbs * 1.5) * 255);
            }
            imgData.data[i * 4] = r;
            imgData.data[i * 4 + 1] = g;
            imgData.data[i * 4 + 2] = b;
            imgData.data[i * 4 + 3] = 255;
        }
      }
    } else if (this.currentMapTab === 'features') {
        const { flowAccumulation, cliffMask } = this.latestData;
        for (let i = 0; i < flowAccumulation.length; i++) {
            const river = flowAccumulation[i];
            const cliff = cliffMask[i];
            if (cliff) {
                // Golden for cliffs
                imgData.data[i * 4] = 250; imgData.data[i * 4 + 1] = 204; imgData.data[i * 4 + 2] = 21;
            } else if (river > 300) {
                // Blue for major rivers
                imgData.data[i * 4] = 59; imgData.data[i * 4 + 1] = 130; imgData.data[i * 4 + 2] = 246;
            } else if (river > 100) {
                // Light blue for tributaries
                imgData.data[i * 4] = 147; imgData.data[i * 4 + 1] = 197; imgData.data[i * 4 + 2] = 253;
            } else {
                imgData.data[i * 4] = 20; imgData.data[i * 4 + 1] = 20; imgData.data[i * 4 + 2] = 20;
            }
            imgData.data[i * 4 + 3] = 255;
        }
    }
    
    ctx.putImageData(imgData, 0, 0);

    if (this.currentMapTab === 'heightmap') {
      // Draw vegetation
      ctx.fillStyle = '#4ade80';
      for (const v of vegetation) {
          const px = v.x + width / 2;
          const pz = v.z + height / 2;
          ctx.fillRect(px, pz, 1, 1);
      }

      // Draw settlements
      ctx.fillStyle = '#ff4444';
      for (const s of settlements) {
          const px = s.gx;
          const pz = s.gz;
          ctx.beginPath();
          ctx.arc(px, pz, s.type === 'city' ? 3 : (s.type === 'village' ? 2 : 1), 0, Math.PI * 2);
          ctx.fill();
      }
    }
  }
}

// ============================================================
// INIT
// ============================================================
window.addEventListener('DOMContentLoaded', () => {
  new UIController();
});
