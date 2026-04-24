# Use a lightweight Nginx image
FROM docker.io/library/nginx:alpine

# Metadata
LABEL maintainer="Terra3D Team"
LABEL version="1.0"
LABEL description="Terra3D - Realistic 3D Terrain Generator"

# Copy static assets to Nginx default public directory
# Since we have a .dockerignore, we can copy current directory
COPY . /usr/share/nginx/html

# Expose port 80
EXPOSE 80

# Start Nginx in the foreground
CMD ["nginx", "-g", "daemon off;"]
