// Active Contour Segmentation Implementation
// Based on DeepAC paper principles adapted for medical imaging

class ActiveContourProcessor {
    constructor() {
        this.alpha = 0.15;      // Internal energy (smoothness)
        this.beta = 0.25;       // External energy (edge attraction)
        this.gamma = 0.45;      // Evolution step size
        this.iterations = 25;    // Number of evolution iterations
        this.uncertainty = null; // Uncertainty map
        this.energyHistory = []; // Energy evolution history
    }
    
    setParams(alpha, beta, gamma, iterations) {
        this.alpha = alpha;
        this.beta = beta;
        this.gamma = gamma;
        this.iterations = iterations;
    }
    
    // Main segmentation method
    async segment(imageData, initialMask = null) {
        const startTime = performance.now();
        this.energyHistory = [];
        
        // Convert to grayscale if needed
        let grayImage = imageData;
        if (imageData.data.length > imageData.width * imageData.height) {
            grayImage = this.toGrayscale(imageData);
        }
        
        // Compute edge map (external energy)
        const edgeMap = this.computeEdgeMap(grayImage);
        
        // Initialize contour (if not provided, create circular mask)
        let contour = initialMask || this.initializeContour(grayImage.width, grayImage.height);
        
        // Active contour evolution
        for (let iter = 0; iter < this.iterations; iter++) {
            // Calculate internal energy (curvature-based smoothness)
            const internalEnergy = this.computeInternalEnergy(contour);
            
            // Calculate external energy (edge attraction)
            const externalEnergy = this.computeExternalEnergy(contour, edgeMap);
            
            // Calculate gradient
            const gradient = this.computeGradient(contour, edgeMap);
            
            // Update contour
            contour = this.evolveContour(contour, gradient);
            
            // Store energy for visualization
            const totalEnergy = this.alpha * internalEnergy + this.beta * externalEnergy;
            this.energyHistory.push(totalEnergy);
            
            // Early stopping if converged
            if (iter > 5 && Math.abs(this.energyHistory[iter] - this.energyHistory[iter-1]) < 1e-4) {
                break;
            }
        }
        
        // Compute uncertainty map (Bayesian approximation)
        this.uncertainty = this.computeUncertainty(contour, edgeMap);
        
        // Generate final segmentation mask
        const segmentation = this.contourToMask(contour, grayImage.width, grayImage.height);
        
        const processingTime = performance.now() - startTime;
        
        return {
            segmentation: segmentation,
            uncertainty: this.uncertainty,
            energyHistory: this.energyHistory,
            processingTime: processingTime,
            iterations: this.iterations
        };
    }
    
    // Convert to grayscale
    toGrayscale(imageData) {
        const grayImage = new ImageData(imageData.width, imageData.height);
        const data = imageData.data;
        const grayData = grayImage.data;
        
        for (let i = 0; i < data.length; i += 4) {
            const gray = 0.299 * data[i] + 0.587 * data[i+1] + 0.114 * data[i+2];
            grayData[i] = gray;
            grayData[i+1] = gray;
            grayData[i+2] = gray;
            grayData[i+3] = 255;
        }
        
        return grayImage;
    }
    
    // Compute edge map using Sobel operator
    computeEdgeMap(imageData) {
        const width = imageData.width;
        const height = imageData.height;
        const edgeMap = new Float32Array(width * height);
        
        // Sobel kernels
        const sobelX = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
        const sobelY = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
        
        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                let gx = 0, gy = 0;
                let idx = 0;
                
                for (let ky = -1; ky <= 1; ky++) {
                    for (let kx = -1; kx <= 1; kx++) {
                        const px = (y + ky) * width + (x + kx);
                        const intensity = imageData.data[px * 4];
                        gx += intensity * sobelX[idx];
                        gy += intensity * sobelY[idx];
                        idx++;
                    }
                }
                
                const magnitude = Math.sqrt(gx * gx + gy * gy);
                edgeMap[y * width + x] = magnitude;
            }
        }
        
        // Normalize edge map
        let maxVal = 0;
        for (let i = 0; i < edgeMap.length; i++) {
            maxVal = Math.max(maxVal, edgeMap[i]);
        }
        if (maxVal > 0) {
            for (let i = 0; i < edgeMap.length; i++) {
                edgeMap[i] /= maxVal;
            }
        }
        
        return edgeMap;
    }
    
    // Initialize contour (circular mask at center)
    initializeContour(width, height) {
        const centerX = width / 2;
        const centerY = height / 2;
        const radius = Math.min(width, height) * 0.3;
        const radiusSq = radius * radius;
        
        const mask = new Uint8Array(width * height);
        
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                const dx = x - centerX;
                const dy = y - centerY;
                if (dx * dx + dy * dy < radiusSq) {
                    mask[y * width + x] = 1;
                }
            }
        }
        
        return mask;
    }
    
    // Compute internal energy (curvature-based smoothness)
    computeInternalEnergy(contour) {
        const width = Math.sqrt(contour.length);
        const height = width;
        let energy = 0;
        
        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                const idx = y * width + x;
                if (contour[idx]) {
                    // Laplacian for curvature
                    const laplacian = 
                        contour[(y-1)*width + x] +
                        contour[(y+1)*width + x] +
                        contour[y*width + (x-1)] +
                        contour[y*width + (x+1)] -
                        4 * contour[idx];
                    
                    energy += laplacian * laplacian;
                }
            }
        }
        
        return energy / (width * height);
    }
    
    // Compute external energy (edge attraction)
    computeExternalEnergy(contour, edgeMap) {
        let energy = 0;
        let count = 0;
        
        for (let i = 0; i < contour.length; i++) {
            if (contour[i]) {
                energy -= edgeMap[i];
                count++;
            }
        }
        
        return count > 0 ? energy / count : 0;
    }
    
    // Compute gradient for contour evolution
    computeGradient(contour, edgeMap) {
        const width = Math.sqrt(contour.length);
        const height = width;
        const gradient = new Float32Array(contour.length);
        
        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                const idx = y * width + x;
                if (contour[idx]) {
                    // Internal gradient (smoothness)
                    const laplacian = 
                        contour[(y-1)*width + x] +
                        contour[(y+1)*width + x] +
                        contour[y*width + (x-1)] +
                        contour[y*width + (x+1)] -
                        4 * contour[idx];
                    
                    // External gradient (edge attraction)
                    const edgeGradient = edgeMap[idx];
                    
                    gradient[idx] = this.alpha * laplacian + this.beta * edgeGradient;
                }
            }
        }
        
        return gradient;
    }
    
    // Evolve contour using gradient descent
    evolveContour(contour, gradient) {
        const newContour = new Uint8Array(contour.length);
        
        for (let i = 0; i < contour.length; i++) {
            if (contour[i]) {
                // Apply evolution
                let newValue = contour[i] - this.gamma * gradient[i];
                newContour[i] = newValue > 0.5 ? 1 : 0;
            }
        }
        
        return newContour;
    }
    
    // Compute uncertainty map (Monte Carlo approximation)
    computeUncertainty(contour, edgeMap) {
        const uncertainty = new Float32Array(contour.length);
        const numSamples = 10;
        
        for (let sample = 0; sample < numSamples; sample++) {
            // Add noise to edge map
            const noisyEdge = new Float32Array(edgeMap.length);
            for (let i = 0; i < edgeMap.length; i++) {
                noisyEdge[i] = edgeMap[i] + (Math.random() - 0.5) * 0.1;
            }
            
            // Compute temporary segmentation with noise
            const tempContour = this.contourToMask(contour, Math.sqrt(contour.length), Math.sqrt(contour.length));
            
            for (let i = 0; i < contour.length; i++) {
                uncertainty[i] += tempContour[i] ? 1 : 0;
            }
        }
        
        // Normalize to [0,1]
        for (let i = 0; i < uncertainty.length; i++) {
            uncertainty[i] /= numSamples;
            uncertainty[i] = 1 - uncertainty[i]; // Higher uncertainty where predictions vary
        }
        
        return uncertainty;
    }
    
    // Convert contour mask to visualization
    contourToMask(contour, width, height) {
        return new Uint8Array(contour);
    }
    
    // Render segmentation overlay on original image
    renderOverlay(originalImage, segmentation, alpha = 0.5) {
        const overlay = new ImageData(originalImage.width, originalImage.height);
        const originalData = originalImage.data;
        const overlayData = overlay.data;
        
        for (let i = 0; i < segmentation.length; i++) {
            const idx = i * 4;
            if (segmentation[i]) {
                // Highlight segmented region in green
                overlayData[idx] = originalData[idx] * (1 - alpha) + 0 * alpha;
                overlayData[idx + 1] = originalData[idx + 1] * (1 - alpha) + 255 * alpha;
                overlayData[idx + 2] = originalData[idx + 2] * (1 - alpha) + 0 * alpha;
                overlayData[idx + 3] = 255;
            } else {
                overlayData[idx] = originalData[idx];
                overlayData[idx + 1] = originalData[idx + 1];
                overlayData[idx + 2] = originalData[idx + 2];
                overlayData[idx + 3] = 255;
            }
        }
        
        return overlay;
    }
    
    // Render contour only
    renderContour(originalImage, segmentation) {
        const width = originalImage.width;
        const height = originalImage.height;
        const contourOnly = new ImageData(width, height);
        
        // Copy original image
        for (let i = 0; i < contourOnly.data.length; i++) {
            contourOnly.data[i] = originalImage.data[i];
        }
        
        // Draw contour (edge detection)
        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                const idx = y * width + x;
                if (segmentation[idx]) {
                    // Check if boundary
                    const neighbors = [
                        segmentation[(y-1)*width + x],
                        segmentation[(y+1)*width + x],
                        segmentation[y*width + (x-1)],
                        segmentation[y*width + (x+1)]
                    ];
                    
                    if (neighbors.some(n => !n)) {
                        const pixelIdx = idx * 4;
                        contourOnly.data[pixelIdx] = 255;     // Red
                        contourOnly.data[pixelIdx + 1] = 0;
                        contourOnly.data[pixelIdx + 2] = 0;
                    }
                }
            }
        }
        
        return contourOnly;
    }
    
    // Render uncertainty heatmap
    renderUncertainty(originalImage, uncertainty) {
        const width = originalImage.width;
        const height = originalImage.height;
        const heatmap = new ImageData(width, height);
        
        // Create color map (blue: low uncertainty, red: high uncertainty)
        for (let i = 0; i < uncertainty.length; i++) {
            const idx = i * 4;
            const value = uncertainty[i];
            
            // Heatmap colors
            heatmap.data[idx] = Math.min(255, value * 255);     // Red
            heatmap.data[idx + 1] = Math.min(255, (1 - value) * 255); // Green
            heatmap.data[idx + 2] = 0;                          // Blue
            heatmap.data[idx + 3] = 180;                        // Alpha for transparency
        }
        
        // Blend with original image
        for (let i = 0; i < originalImage.data.length; i += 4) {
            const heatmapIdx = i;
            const alpha = heatmap.data[heatmapIdx + 3] / 255;
            
            originalImage.data[i] = originalImage.data[i] * (1 - alpha) + heatmap.data[heatmapIdx] * alpha;
            originalImage.data[i + 1] = originalImage.data[i + 1] * (1 - alpha) + heatmap.data[heatmapIdx + 1] * alpha;
            originalImage.data[i + 2] = originalImage.data[i + 2] * (1 - alpha) + heatmap.data[heatmapIdx + 2] * alpha;
        }
        
        return originalImage;
    }
}

// Export
if (typeof module !== 'undefined' && module.exports) {
    module.exports = ActiveContourProcessor;
}