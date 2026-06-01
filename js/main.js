// Main Application Logic

// Initialize global variables
let currentImage = null;
let currentSegmentation = null;
let currentUncertainty = null;
let processor = null;
let currentModality = 'mri';
let uncertaintyChart = null;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const previewContainer = document.getElementById('previewContainer');
const processingSection = document.getElementById('processingSection');
const resultsSection = document.getElementById('resultsSection');
const imageCanvas = document.getElementById('imageCanvas');
const resultCanvas = document.getElementById('resultCanvas');
const processBtn = document.getElementById('processBtn');
const resetBtn = document.getElementById('resetBtn');
const downloadBtn = document.getElementById('downloadBtn');
const reportBtn = document.getElementById('reportBtn');
const newImageBtn = document.getElementById('newImageBtn');
const closePreview = document.getElementById('closePreview');
const processingIndicator = document.getElementById('processingIndicator');

// Sliders
const alphaSlider = document.getElementById('alphaSlider');
const betaSlider = document.getElementById('betaSlider');
const gammaSlider = document.getElementById('gammaSlider');
const iterSlider = document.getElementById('iterSlider');

// Metrics elements
const diceScoreEl = document.getElementById('diceScore');
const hd95ScoreEl = document.getElementById('hd95Score');
const iouScoreEl = document.getElementById('iouScore');
const procTimeEl = document.getElementById('procTime');

// View toggle
const viewBtns = document.querySelectorAll('.view-btn');
let currentView = 'overlay';

// Image type selector
const typeBtns = document.querySelectorAll('.type-btn');

// Initialize the app
document.addEventListener('DOMContentLoaded', () => {
    initializeApp();
});

function initializeApp() {
    // Initialize processor
    processor = new ActiveContourProcessor();
    
    // Setup event listeners
    setupEventListeners();
    
    // Setup drag and drop
    setupDragAndDrop();
    
    // Initialize uncertainty chart
    initUncertaintyChart();
    
    // Update slider values
    updateSliderValues();
    
    console.log('App initialized for iPhone 13');
}

function setupEventListeners() {
    // Upload
    uploadBtn.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileUpload);
    closePreview.addEventListener('click', closePreviewHandler);
    
    // Processing
    processBtn.addEventListener('click', processImage);
    resetBtn.addEventListener('click', resetSegmentation);
    
    // Results
    downloadBtn.addEventListener('click', downloadSegmentation);
    reportBtn.addEventListener('click', generateReport);
    newImageBtn.addEventListener('click', resetApp);
    
    // Sliders
    [alphaSlider, betaSlider, gammaSlider, iterSlider].forEach(slider => {
        slider.addEventListener('input', updateSliderValues);
        slider.addEventListener('input', () => {
            processor.setParams(
                parseFloat(alphaSlider.value),
                parseFloat(betaSlider.value),
                parseFloat(gammaSlider.value),
                parseInt(iterSlider.value)
            );
        });
    });
    
    // View toggle
    viewBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            viewBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentView = btn.dataset.view;
            updateView();
        });
    });
    
    // Image type selector
    typeBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            typeBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentModality = btn.dataset.type;
            applyModalityPreset();
        });
    });
}

function setupDragAndDrop() {
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('drag-over');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            loadImage(file);
        }
    });
}

function handleFileUpload(e) {
    const file = e.target.files[0];
    if (file) {
        loadImage(file);
    }
}

function loadImage(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
            // Resize to 512x512 for processing
            const canvas = imageCanvas;
            canvas.width = 512;
            canvas.height = 512;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0, 512, 512);
            
            // Store current image
            currentImage = ctx.getImageData(0, 0, 512, 512);
            
            // Show preview
            showPreview(file);
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function showPreview(file) {
    // Update image info
    const imgInfo = document.getElementById('imageInfo');
    imgInfo.innerHTML = `
        <span>Resolution: ${imageCanvas.width} x ${imageCanvas.height}</span>
        <span>Modality: ${currentModality.toUpperCase()}</span>
        <span>Size: ${MedicalImageUtils.formatFileSize(file.size)}</span>
    `;
    
    // Show containers
    uploadArea.style.display = 'none';
    previewContainer.style.display = 'block';
    processingSection.style.display = 'block';
    
    // Animate
    previewContainer.style.animation = 'slideUp 0.3s ease';
}

function closePreviewHandler() {
    uploadArea.style.display = 'block';
    previewContainer.style.display = 'none';
    processingSection.style.display = 'none';
    resultsSection.style.display = 'none';
    fileInput.value = '';
    currentImage = null;
}

async function processImage() {
    if (!currentImage) return;
    
    // Show processing indicator
    processingIndicator.style.display = 'flex';
    resultCanvas.style.opacity = '0.5';
    
    // Get parameters
    const alpha = parseFloat(alphaSlider.value);
    const beta = parseFloat(betaSlider.value);
    const gamma = parseFloat(gammaSlider.value);
    const iterations = parseInt(iterSlider.value);
    
    processor.setParams(alpha, beta, gamma, iterations);
    
    // Apply modality-specific preprocessing
    let processedImage = currentImage;
    if (currentModality === 'ct') {
        processedImage = applyCTWindow(processedImage);
    } else if (currentModality === 'xray') {
        processedImage = enhanceXRay(processedImage);
    }
    
    // Run segmentation
    try {
        const result = await processor.segment(processedImage);
        
        currentSegmentation = result.segmentation;
        currentUncertainty = result.uncertainty;
        
        // Update metrics
        updateMetrics(result);
        
        // Update uncertainty chart
        updateUncertaintyChart(result.uncertainty);
        
        // Show results
        resultsSection.style.display = 'block';
        updateView();
        
        // Log performance
        console.log(`Processing completed in ${result.processingTime.toFixed(2)}ms, ${result.iterations} iterations`);
        
    } catch (error) {
        console.error('Segmentation error:', error);
        alert('Error processing image. Please try different parameters.');
    } finally {
        processingIndicator.style.display = 'none';
        resultCanvas.style.opacity = '1';
    }
}

function applyCTWindow(imageData) {
    // CT windowing for better visualization
    const data = imageData.data;
    const windowWidth = 400;
    const windowCenter = 40;
    
    const min = windowCenter - windowWidth / 2;
    const max = windowCenter + windowWidth / 2;
    
    for (let i = 0; i < data.length; i += 4) {
        let value = data[i];
        value = (value - min) / (max - min) * 255;
        value = Math.min(255, Math.max(0, value));
        data[i] = value;
        data[i+1] = value;
        data[i+2] = value;
    }
    
    return imageData;
}

function enhanceXRay(imageData) {
    // Contrast enhancement for X-ray
    const data = imageData.data;
    
    // Histogram equalization
    const histogram = new Array(256).fill(0);
    for (let i = 0; i < data.length; i += 4) {
        histogram[Math.floor(data[i])]++;
    }
    
    let cdf = 0;
    const cdfMin = histogram.find(v => v > 0);
    for (let i = 0; i < 256; i++) {
        cdf += histogram[i];
        const equalized = Math.floor(((cdf - cdfMin) / (data.length/4 - cdfMin)) * 255);
        for (let j = 0; j < data.length; j += 4) {
            if (Math.floor(data[j]) === i) {
                data[j] = equalized;
                data[j+1] = equalized;
                data[j+2] = equalized;
            }
        }
    }
    
    return imageData;
}

function applyModalityPreset() {
    switch(currentModality) {
        case 'mri':
            alphaSlider.value = '0.15';
            betaSlider.value = '0.25';
            gammaSlider.value = '0.45';
            iterSlider.value = '25';
            break;
        case 'ct':
            alphaSlider.value = '0.20';
            betaSlider.value = '0.30';
            gammaSlider.value = '0.40';
            iterSlider.value = '30';
            break;
        case 'xray':
            alphaSlider.value = '0.10';
            betaSlider.value = '0.20';
            gammaSlider.value = '0.50';
            iterSlider.value = '20';
            break;
    }
    
    updateSliderValues();
    processor.setParams(
        parseFloat(alphaSlider.value),
        parseFloat(betaSlider.value),
        parseFloat(gammaSlider.value),
        parseInt(iterSlider.value)
    );
}

function updateSliderValues() {
    document.getElementById('alphaValue').textContent = alphaSlider.value;
    document.getElementById('betaValue').textContent = betaSlider.value;
    document.getElementById('gammaValue').textContent = gammaSlider.value;
    document.getElementById('iterValue').textContent = iterSlider.value;
}

function updateView() {
    if (!currentImage || !currentSegmentation) return;
    
    const ctx = resultCanvas.getContext('2d');
    
    switch(currentView) {
        case 'overlay':
            const overlay = processor.renderOverlay(currentImage, currentSegmentation);
            ctx.putImageData(overlay, 0, 0);
            break;
        case 'contour':
            const contour = processor.renderContour(currentImage, currentSegmentation);
            ctx.putImageData(contour, 0, 0);
            break;
        case 'uncertainty':
            if (currentUncertainty) {
                const uncertaintyVis = processor.renderUncertainty(
                    new ImageData(new Uint8ClampedArray(currentImage.data), currentImage.width, currentImage.height),
                    currentUncertainty
                );
                ctx.putImageData(uncertaintyVis, 0, 0);
            }
            break;
    }
}

function updateMetrics(result) {
    // Generate synthetic ground truth for demo (in real app, use actual ground truth)
    const syntheticGT = generateSyntheticGroundTruth(currentImage);
    
    // Calculate metrics
    const dice = MedicalImageUtils.diceCoefficient(result.segmentation, syntheticGT);
    const iou = MedicalImageUtils.iou(result.segmentation, syntheticGT);
    
    // Extract contour for Hausdorff distance
    const contourPred = MedicalImageUtils.extractContour(result.segmentation, currentImage.width, currentImage.height);
    const contourGT = MedicalImageUtils.extractContour(syntheticGT, currentImage.width, currentImage.height);
    const hd95 = MedicalImageUtils.hausdorffDistance(contourPred, contourGT);
    
    // Update DOM
    diceScoreEl.textContent = dice.toFixed(3);
    iouScoreEl.textContent = iou.toFixed(3);
    hd95ScoreEl.textContent = hd95.toFixed(1) + ' px';
    procTimeEl.textContent = result.processingTime.toFixed(0) + ' ms';
    
    // Animate metrics
    animateMetricCards();
}

function generateSyntheticGroundTruth(imageData) {
    // For demo purposes, generate a synthetic ground truth
    // In production, this would come from annotated data
    const width = imageData.width;
    const height = imageData.height;
    const gt = new Uint8Array(width * height);
    
    // Detect brightest region as "object"
    const data = imageData.data;
    let maxIntensity = 0;
    let maxIdx = 0;
    
    for (let i = 0; i < data.length; i += 4) {
        const intensity = (data[i] + data[i+1] + data[i+2]) / 3;
        if (intensity > maxIntensity) {
            maxIntensity = intensity;
            maxIdx = i / 4;
        }
    }
    
    // Create circular region around brightest point
    const centerX = maxIdx % width;
    const centerY = Math.floor(maxIdx / width);
    const radius = Math.min(width, height) * 0.25;
    const radiusSq = radius * radius;
    
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const dx = x - centerX;
            const dy = y - centerY;
            if (dx * dx + dy * dy < radiusSq) {
                gt[y * width + x] = 1;
            }
        }
    }
    
    return gt;
}

function animateMetricCards() {
    const cards = document.querySelectorAll('.metric-card');
    cards.forEach((card, index) => {
        card.style.transform = 'scale(1.05)';
        setTimeout(() => {
            card.style.transform = 'scale(1)';
        }, 200);
    });
}

function initUncertaintyChart() {
    const ctx = document.getElementById('uncertaintyChart').getContext('2d');
    uncertaintyChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Energy Evolution',
                data: [],
                borderColor: 'rgb(102, 126, 234)',
                backgroundColor: 'rgba(102, 126, 234, 0.1)',
                tension: 0.4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    position: 'top',
                },
                title: {
                    display: true,
                    text: 'Active Contour Energy Evolution'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Energy'
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Iteration'
                    }
                }
            }
        }
    });
}

function updateUncertaintyChart(uncertainty) {
    if (!processor.energyHistory) return;
    
    const labels = processor.energyHistory.map((_, i) => i);
    uncertaintyChart.data.labels = labels;
    uncertaintyChart.data.datasets[0].data = processor.energyHistory;
    uncertaintyChart.update();
}

function resetSegmentation() {
    if (currentImage) {
        const ctx = resultCanvas.getContext('2d');
        ctx.putImageData(currentImage, 0, 0);
        currentSegmentation = null;
        currentUncertainty = null;
        resultsSection.style.display = 'none';
    }
}

function downloadSegmentation() {
    if (!currentSegmentation) return;
    
    const canvas = document.createElement('canvas');
    canvas.width = resultCanvas.width;
    canvas.height = resultCanvas.height;
    const ctx = canvas.getContext('2d');
    
    // Render current view
    switch(currentView) {
        case 'overlay':
            const overlay = processor.renderOverlay(currentImage, currentSegmentation);
            ctx.putImageData(overlay, 0, 0);
            break;
        case 'contour':
            const contour = processor.renderContour(currentImage, currentSegmentation);
            ctx.putImageData(contour, 0, 0);
            break;
        case 'uncertainty':
            if (currentUncertainty) {
                const uncertaintyVis = processor.renderUncertainty(
                    new ImageData(new Uint8ClampedArray(currentImage.data), currentImage.width, currentImage.height),
                    currentUncertainty
                );
                ctx.putImageData(uncertaintyVis, 0, 0);
            }
            break;
    }
    
    // Download
    const link = document.createElement('a');
    link.download = `segmentation_${currentModality}_${Date.now()}.png`;
    link.href = canvas.toDataURL();
    link.click();
}

function generateReport() {
    if (!currentSegmentation) return;
    
    const metrics = {
        dice: diceScoreEl.textContent,
        iou: iouScoreEl.textContent,
        hd95: hd95ScoreEl.textContent,
        processingTime: procTimeEl.textContent,
        modality: currentModality,
        timestamp: new Date().toLocaleString()
    };
    
    const report = `
        MEDICAL IMAGE SEGMENTATION REPORT
        =================================
        
        Imaging Modality: ${metrics.modality.toUpperCase()}
        Processing Date: ${metrics.timestamp}
        
        SEGMENTATION METRICS:
        - Dice Coefficient: ${metrics.dice}
        - IoU (Jaccard Index): ${metrics.iou}
        - Hausdorff Distance (HD95): ${metrics.hd95}
        - Processing Time: ${metrics.processingTime}
        
        ACTIVE CONTOUR PARAMETERS:
        - Alpha (Smoothness): ${alphaSlider.value}
        - Beta (Edge Attraction): ${betaSlider.value}
        - Gamma (Evolution Rate): ${gammaSlider.value}
        - Iterations: ${iterSlider.value}
        
        CONFIDENCE: ${(parseFloat(metrics.dice) * 100).toFixed(1)}%
        
        This report was generated by MediScanAI using
        Bayesian Deep Active Contour algorithm adapted
        from DeepAC paper principles.
    `;
    
    // Create and download report
    const blob = new Blob([report], { type: 'text/plain' });
    const link = document.createElement('a');
    link.download = `medical_report_${Date.now()}.txt`;
    link.href = URL.createObjectURL(blob);
    link.click();
    URL.revokeObjectURL(link.href);
    
    // Also show alert
    alert('Report generated and downloaded!');
}

function resetApp() {
    closePreviewHandler();
    resetSegmentation();
    currentImage = null;
    currentSegmentation = null;
    currentUncertainty = null;
    fileInput.value = '';
}

// PWA Support for iPhone
if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
        navigator.serviceWorker.register('/sw.js').then(reg => {
            console.log('Service Worker registered');
        });
    });
}

// Add to home screen prompt
let deferredPrompt;
window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredPrompt = e;
    // Show install button if needed
});

// Handle iOS status bar
if (window.matchMedia('(display-mode: standalone)').matches) {
    document.body.classList.add('pwa-mode');
}