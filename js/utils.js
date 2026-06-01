// Utility Functions for Medical Image Processing

class MedicalImageUtils {
    
    // Convert image to grayscale
    static toGrayscale(imageData) {
        const data = imageData.data;
        for (let i = 0; i < data.length; i += 4) {
            const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
            data[i] = gray;
            data[i + 1] = gray;
            data[i + 2] = gray;
        }
        return imageData;
    }
    
    // Apply Gaussian blur
    static gaussianBlur(imageData, kernelSize = 5, sigma = 1.5) {
        // Simple convolution implementation
        const width = imageData.width;
        const height = imageData.height;
        const kernel = this.generateGaussianKernel(kernelSize, sigma);
        const output = new ImageData(width, height);
        
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                let r = 0, g = 0, b = 0, a = 0;
                let weightSum = 0;
                
                for (let ky = -Math.floor(kernelSize/2); ky <= Math.floor(kernelSize/2); ky++) {
                    for (let kx = -Math.floor(kernelSize/2); kx <= Math.floor(kernelSize/2); kx++) {
                        const px = Math.min(width - 1, Math.max(0, x + kx));
                        const py = Math.min(height - 1, Math.max(0, y + ky));
                        const idx = (py * width + px) * 4;
                        const kw = kernel[ky + Math.floor(kernelSize/2)][kx + Math.floor(kernelSize/2)];
                        
                        r += imageData.data[idx] * kw;
                        g += imageData.data[idx + 1] * kw;
                        b += imageData.data[idx + 2] * kw;
                        a += imageData.data[idx + 3] * kw;
                        weightSum += kw;
                    }
                }
                
                const outIdx = (y * width + x) * 4;
                output.data[outIdx] = r / weightSum;
                output.data[outIdx + 1] = g / weightSum;
                output.data[outIdx + 2] = b / weightSum;
                output.data[outIdx + 3] = a / weightSum;
            }
        }
        
        return output;
    }
    
    // Generate Gaussian kernel
    static generateGaussianKernel(size, sigma) {
        const kernel = [];
        const center = Math.floor(size / 2);
        let sum = 0;
        
        for (let i = 0; i < size; i++) {
            kernel[i] = [];
            for (let j = 0; j < size; j++) {
                const x = i - center;
                const y = j - center;
                const value = Math.exp(-(x*x + y*y) / (2 * sigma * sigma)) / (2 * Math.PI * sigma * sigma);
                kernel[i][j] = value;
                sum += value;
            }
        }
        
        // Normalize
        for (let i = 0; i < size; i++) {
            for (let j = 0; j < size; j++) {
                kernel[i][j] /= sum;
            }
        }
        
        return kernel;
    }
    
    // Compute image gradient (Sobel)
    static computeGradient(imageData) {
        const width = imageData.width;
        const height = imageData.height;
        const gradientX = new Float32Array(width * height);
        const gradientY = new Float32Array(width * height);
        
        // Sobel kernels
        const sobelX = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
        const sobelY = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
        
        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                let gx = 0, gy = 0;
                let idx = 0;
                
                for (let ky = -1; ky <= 1; ky++) {
                    for (let kx = -1; kx <= 1; kx++) {
                        const px = x + kx;
                        const py = y + ky;
                        const pixelIdx = (py * width + px) * 4;
                        const intensity = imageData.data[pixelIdx];
                        
                        gx += intensity * sobelX[idx];
                        gy += intensity * sobelY[idx];
                        idx++;
                    }
                }
                
                const outIdx = y * width + x;
                gradientX[outIdx] = gx;
                gradientY[outIdx] = gy;
            }
        }
        
        return { gradientX, gradientY };
    }
    
    // Compute edge map from gradient
    static computeEdgeMap(gradientX, gradientY) {
        const magnitude = new Float32Array(gradientX.length);
        for (let i = 0; i < gradientX.length; i++) {
            magnitude[i] = Math.sqrt(gradientX[i] * gradientX[i] + gradientY[i] * gradientY[i]);
        }
        return magnitude;
    }
    
    // Calculate Dice coefficient
    static diceCoefficient(seg1, seg2) {
        let intersection = 0;
        let sum1 = 0;
        let sum2 = 0;
        
        for (let i = 0; i < seg1.length; i++) {
            intersection += seg1[i] && seg2[i] ? 1 : 0;
            sum1 += seg1[i] ? 1 : 0;
            sum2 += seg2[i] ? 1 : 0;
        }
        
        return (2 * intersection) / (sum1 + sum2 + 1e-6);
    }
    
    // Calculate Hausdorff distance (simplified)
    static hausdorffDistance(contour1, contour2) {
        let maxMin1 = 0;
        let maxMin2 = 0;
        
        for (let p1 of contour1) {
            let minDist = Infinity;
            for (let p2 of contour2) {
                const dist = Math.hypot(p1.x - p2.x, p1.y - p2.y);
                minDist = Math.min(minDist, dist);
            }
            maxMin1 = Math.max(maxMin1, minDist);
        }
        
        for (let p2 of contour2) {
            let minDist = Infinity;
            for (let p1 of contour1) {
                const dist = Math.hypot(p2.x - p1.x, p2.y - p1.y);
                minDist = Math.min(minDist, dist);
            }
            maxMin2 = Math.max(maxMin2, minDist);
        }
        
        return Math.max(maxMin1, maxMin2);
    }
    
    // Calculate IoU
    static iou(seg1, seg2) {
        let intersection = 0;
        let union = 0;
        
        for (let i = 0; i < seg1.length; i++) {
            intersection += seg1[i] && seg2[i] ? 1 : 0;
            union += seg1[i] || seg2[i] ? 1 : 0;
        }
        
        return intersection / (union + 1e-6);
    }
    
    // Extract contour from binary mask
    static extractContour(mask, width, height) {
        const contour = [];
        
        for (let y = 1; y < height - 1; y++) {
            for (let x = 1; x < width - 1; x++) {
                const idx = y * width + x;
                if (mask[idx]) {
                    // Check if boundary
                    const neighbors = [
                        mask[(y-1)*width + x], mask[(y+1)*width + x],
                        mask[y*width + (x-1)], mask[y*width + (x+1)]
                    ];
                    
                    if (neighbors.some(n => !n)) {
                        contour.push({ x, y });
                    }
                }
            }
        }
        
        return contour;
    }
    
    // Format file size
    static formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }
    
    // Generate random ID
    static generateId() {
        return Date.now().toString(36) + Math.random().toString(36).substr(2);
    }
}

// Export for use
if (typeof module !== 'undefined' && module.exports) {
    module.exports = MedicalImageUtils;
}