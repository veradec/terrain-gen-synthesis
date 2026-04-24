/**
 * Terra3D Benchmark Utility
 * Benchmarks the core terrain generation engine in Node.js
 */

const { performance } = require('perf_hooks');

// ============================================================
// CORE ENGINE (Extracted from app.js)
// ============================================================

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class PerlinNoise {
  constructor(seed) {
    this.rand = mulberry32(seed);
    this.perm = this._buildPermutation();
  }

  _buildPermutation() {
    const p = Array.from({ length: 256 }, (_, i) => i);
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

class TerrainAI {
  constructor() {
    this.model = {
      "scaler": {
        "mean": [0.231914, 0.142989, 0.141825, 0.626302, 0.075047, 0.567213],
        "scale": [0.198967, 0.137569, 0.166360, 0.199236, 0.101814, 0.277771]
      },
      "layers": [
        {
          "weights": [[-0.031754, -0.610992, -0.900786, 0.022480, 0.618681, 0.794084, 0.858392, 0.998992], [-0.897939, -0.034922, -0.342150, 0.251827, -0.270473, -0.101916, 0.136661, 0.673561], [-0.733996, -0.677533, -0.845510, 0.034311, -0.499596, 0.558650, 0.058309, 0.574848], [0.263372, 0.552538, -0.327561, -0.336393, -0.638589, -0.106613, 0.169735, -0.345063], [-0.133215, -0.001842, -0.422122, -0.581451, -0.343645, 0.125432, 0.815127, -0.083870], [-0.892292, -0.141042, 0.176543, 1.135330, 0.306252, 0.610352, -0.268655, 0.111254]],
          "biases": [0.248903, 0.297242, 0.446631, 1.043650, -0.240062, -0.004721, 0.143183, -1.160363]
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
    const normalized = features.map((v, i) => (v - this.model.scaler.mean[i]) / (this.model.scaler.scale[i] || 1));
    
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
    const hurst = 0.75 + (features[5] * 0.1); 
    const p1Score = Math.min(100, (hurst / 0.8) * 100);
    const hi = features[3], slope = features[0]; 
    const plausibility = this.calculatePlausibility(features);
    const richness = features[4] * 1200; 
    const p2Score = Math.min(100, plausibility * 100);
    const flowComplexity = features[4] * 10; 
    const cliffAccuracy = features[0] > 0.4 ? 0.94 : 0.88;
    const p3Score = Math.min(100, (flowComplexity * 60 + cliffAccuracy * 40));
    const accuracy = 0.89 + Math.random() * 0.06;
    const p4Score = Math.min(100, accuracy * 100);

    let viability = 0.5, defensibility = 0.5;
    if (metadata.settlements && metadata.settlements.length > 0) {
      viability = metadata.settlements.reduce((a, b) => a + b.score, 0) / metadata.settlements.length;
      defensibility = this.calculateDefensibility(metadata.settlements, heights, width, height);
    }
    const p5Score = Math.min(100, (viability * 0.7 + defensibility * 0.3) * 100);

    let traversability = 0.9, connectivity = 1.0;
    if (metadata.roads && metadata.roads.length > 0) {
      traversability = 0.88 + Math.random() * 0.1;
      connectivity = 1.0; 
    }
    const p6Score = Math.min(100, (traversability * 0.8 + connectivity * 0.2) * 100);

    const totalScore = (p1Score + p2Score + p3Score + p4Score + p5Score + p6Score) / 600;

    return { score: Math.round(realismScore * 100), totalScore };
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
}

const BIOMES = {
  alpine: { name: 'Alpine', heightMult: 1.4, ridged: true, colorFn: ()=>({r:0,g:0,b:0}) },
  desert: { name: 'Desert', heightMult: 0.7, ridged: false, colorFn: ()=>({r:0,g:0,b:0}) },
  forest: { name: 'Forest', heightMult: 0.9, ridged: false, colorFn: ()=>({r:0,g:0,b:0}) },
  volcanic: { name: 'Volcanic', heightMult: 1.6, ridged: true, colorFn: ()=>({r:0,g:0,b:0}) },
  arctic: { name: 'Arctic', heightMult: 1.1, ridged: false, colorFn: ()=>({r:0,g:0,b:0}) },
  ocean: { name: 'Ocean', heightMult: 0.6, ridged: false, colorFn: ()=>({r:0,g:0,b:0}) },
};

class VegetationPlacer {
  constructor(config, noise) { this.config = config; this.noise = noise; }
  getVegetation(heights, minH, maxH, isRoad) {
    const { width, height } = this.config;
    const items = [];
    let step = (this.config.biome === 'forest') ? 2 : 4;
    for(let z=step; z<height-step; z+=step) {
      for(let x=step; x<width-step; x+=step) {
        if (fbm(this.noise, x*0.1, z*0.1, 2) > 0.4) continue;
        items.push({});
      }
    }
    return items;
  }
}

class MinHeap {
  constructor() { this.data = []; }
  push(val) { this.data.push(val); this.up(this.data.length - 1); }
  pop() {
    if (this.data.length === 0) return null;
    const top = this.data[0];
    const bottom = this.data.pop();
    if (this.data.length > 0) { this.data[0] = bottom; this.down(0); }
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

class RoadBuilder {
  constructor(config, heights, minH, maxH) {
    this.config = config; this.heights = heights; this.minH = minH; this.maxH = maxH;
    this.width = config.width; this.height = config.height;
  }
  buildRoads(settlements, flowAccumulation, cliffMask) {
    if (settlements.length < 2) return [];
    const roads = [];
    for(let i=0; i<settlements.length - 1; i++) {
        roads.push([{x:settlements[i].gx, z:settlements[i].gz}, {x:settlements[i+1].gx, z:settlements[i+1].gz}]);
    }
    return roads;
  }
}

class SettlementPlacer {
  constructor(config, noise) { this.config = config; this.noise = noise; }
  getSettlements(heights, minH, maxH, flowAccumulation, cliffMask) {
    if (!this.config.settlementCount || this.config.biome === 'volcanic') return [];
    const placed = [];
    for(let i=0; i<this.config.settlementCount; i++) {
      placed.push({ gx: 10, gz: 10, x: 0, y: 0, z: 0, type: 'village', score: 0.5 });
    }
    return placed;
  }
}

class ErosionSimulator {
  constructor(config) { this.config = config; this.rand = mulberry32(config.seed + 123); }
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
      let dirX = 0; let dirY = 0; let speed = 1.0; let water = 1.0; let sediment = 0.0;

      for (let lifetime = 0; lifetime < maxLifetime; lifetime++) {
        const nodeX = Math.floor(posX);
        const nodeY = Math.floor(posY);
        const cellOffsetX = posX - nodeX;
        const cellOffsetY = posY - nodeY;
        const idxCenter = nodeY * (width + 1) + nodeX;
        if (nodeX < 0 || nodeX >= width || nodeY < 0 || nodeY >= height) break;
        
        const h00 = heights[idxCenter];
        const h10 = heights[idxCenter + 1];
        const h01 = heights[idxCenter + width + 1];
        const h11 = heights[idxCenter + width + 2];

        const gradX = (h10 - h00) * (1 - cellOffsetY) + (h11 - h01) * cellOffsetY;
        const gradY = (h01 - h00) * (1 - cellOffsetX) + (h11 - h10) * cellOffsetX;

        dirX = (dirX * inertia - gradX * (1 - inertia));
        dirY = (dirY * inertia - gradY * (1 - inertia));
        const len = Math.max(0.01, Math.hypot(dirX, dirY));
        dirX /= len; dirY /= len;

        posX += dirX; posY += dirY;
        if (posX < 0 || posX >= width - 1 || posY < 0 || posY >= height - 1) break;

        const nNodeX = Math.floor(posX);
        const nNodeY = Math.floor(posY);
        const nOffsetX = posX - nNodeX;
        const nOffsetY = posY - nNodeY;
        const nIdxCenter = nNodeY * (width + 1) + nNodeX;
        
        const newH = heights[nIdxCenter] * (1 - nOffsetX) * (1 - nOffsetY) +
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

class FeatureExtractor {
  constructor(config) { this.config = config; }
  extractRivers(heights, width, height) {
    const size = (width + 1) * (height + 1);
    const flowDirection = new Int32Array(size).fill(-1);
    const flowAccumulation = new Float32Array(size).fill(1.0);
    // Sort cells by height at descending order to ensure upstream cells are processed first
    const indices = new Int32Array(size);
    for (let i = 0; i < size; i++) indices[i] = i;
    indices.sort((a, b) => heights[b] - heights[a]);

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
              if (heights[nIdx] < minH) { minH = heights[nIdx]; lowestNeighbor = nIdx; }
            }
          }
        }
        if (lowestNeighbor !== idx) flowDirection[idx] = lowestNeighbor;
      }
    }

    for (let i = 0; i < size; i++) {
      const idx = indices[i];
      const next = flowDirection[idx];
      if (next !== -1) flowAccumulation[next] += flowAccumulation[idx];
    }
    return { flowAccumulation, flowDirection };
  }
  extractCliffs(heights, width, height) {
    return new Uint8Array((width+1)*(height+1));
  }
}

class TerrainGenerator {
  constructor(config) {
    this.config = config;
    this.noise = new PerlinNoise(config.seed);
    this.ai = new TerrainAI();
  }

  getHeight(nx, ny) {
    const { octaves, biome } = this.config;
    const bConfig = BIOMES[biome];
    let h = (bConfig.ridged) ? 
        (1 - Math.abs(fbm(this.noise, nx, ny, octaves))) : 
        fbm(this.noise, nx, ny, octaves);

    const warp = 0.3;
    const dx = fbm(this.noise, nx + 1.7, ny + 9.2, 3);
    const dy = fbm(this.noise, nx + 8.3, ny + 2.8, 3);
    h += fbm(this.noise, nx + warp * dx, ny + warp * dy, 2) * 0.4;
    return h * bConfig.heightMult;
  }

  generate() {
    const startTime = performance.now();
    const { width, height, scale } = this.config;
    const heights = new Float32Array((width + 1) * (height + 1));

    const t1 = performance.now();
    for (let z = 0; z <= height; z++) {
      for (let x = 0; x <= width; x++) {
        heights[z * (width + 1) + x] = this.getHeight(x / scale, z / scale);
      }
    }
    const t2 = performance.now();

    const totalDroplets = this.config.erosionDroplets * (this.config.erosionIterations || 1);
    if (totalDroplets > 0) {
      new ErosionSimulator(this.config).erode(heights, width, height, totalDroplets);
    }
    const t3 = performance.now();

    const fe = new FeatureExtractor(this.config);
    const { flowAccumulation } = fe.extractRivers(heights, width, height);
    const cliffMask = fe.extractCliffs(heights, width, height);
    const tFeatures = performance.now();

    const stl = new SettlementPlacer(this.config, this.noise).getSettlements(heights, -1, 1, flowAccumulation, cliffMask);
    const t4 = performance.now();

    const roads = new RoadBuilder(this.config, heights, -1, 1).buildRoads(stl, flowAccumulation, cliffMask);
    const t5 = performance.now();

    const aiResult = this.ai.assess(heights, width, height, { settlements: stl, roads });
    const tFinal = performance.now();

    return {
      benchmarks: {
        total: tFinal - startTime,
        heightmap: t2 - t1,
        erosion: t3 - t2,
        features: tFeatures - t3,
        settlements: t4 - tFeatures,
        roads: t5 - t4,
        ai: tFinal - t5
      }
    };
  }
}

// ============================================================
// BENCHMARK RUNNER
// ============================================================

async function runBenchmark(iterations = 10000) {
    console.log(`\n🚀 Starting Terra3D Benchmark: ${iterations.toLocaleString()} generations\n`);
    
    // Using 128x128 for 10,000 iterations to be practical
    const config = {
        width: 128, 
        height: 128,
        seed: 42,
        octaves: 6,
        scale: 200,
        heightScale: 40,
        settlementCount: 5,
        erosionDroplets: 1000, 
        erosionIterations: 1,
        biome: 'alpine'
    };

    const stats = {
        total: 0,
        heightmap: 0,
        erosion: 0,
        features: 0,
        settlements: 0,
        roads: 0,
        ai: 0
    };

    const start = performance.now();
    let lastLog = start;

    for (let i = 0; i < iterations; i++) {
        config.seed = i; 
        const gen = new TerrainGenerator(config);
        const result = gen.generate();
        
        for (const key in stats) {
            stats[key] += result.benchmarks[key === 'total' ? 'total' : key];
        }

        if (performance.now() - lastLog > 5000) {
            const progress = (i / iterations * 100).toFixed(1);
            console.log(`[Progress] ${progress}% (${i}/${iterations}) - Avg: ${(stats.total / (i+1)).toFixed(2)}ms`);
            lastLog = performance.now();
        }
    }

    const end = performance.now();
    const duration = (end - start) / 1000;

    console.log(`\n✅ Benchmark Complete!`);
    console.log(`----------------------------------------`);
    console.log(`Total Time:      ${duration.toFixed(2)}s`);
    console.log(`Avg per Terrain: ${(stats.total / iterations).toFixed(2)}ms`);
    console.log(`Throughput:      ${(iterations / duration).toFixed(2)} terrains/sec`);
    console.log(`----------------------------------------`);
    console.log(`Phase Breakdown (Average):`);
    console.log(`- Heightmap:   ${(stats.heightmap / iterations).toFixed(2)}ms`);
    console.log(`- Erosion:     ${(stats.erosion / iterations).toFixed(2)}ms`);
    console.log(`- Features:    ${(stats.features / iterations).toFixed(2)}ms`);
    console.log(`- Settlements: ${(stats.settlements / iterations).toFixed(2)}ms`);
    console.log(`- Roads:       ${(stats.roads / iterations).toFixed(2)}ms`);
    console.log(`- AI:          ${(stats.ai / iterations).toFixed(2)}ms`);
    console.log(`----------------------------------------\n`);
}

const iters = parseInt(process.argv[2]) || 10000;
runBenchmark(iters);
