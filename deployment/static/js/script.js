let selectedAnalysisType = null;
let uploadedFile = null;
const API_BASE_URL = 'http://localhost:5000';

// Analysis type selection
document.querySelectorAll('.analysis-option').forEach(option => {
    option.addEventListener('click', () => {
        document.querySelectorAll('.analysis-option').forEach(opt => opt.classList.remove('selected'));
        option.classList.add('selected');
        selectedAnalysisType = option.dataset.type;
        updateAnalyzeButton();
    });
});

// File upload handling
const uploadSection = document.getElementById('uploadSection');
const fileInput = document.getElementById('fileInput');
const previewSection = document.getElementById('previewSection');
const previewImage = document.getElementById('previewImage');
const fileName = document.getElementById('fileName');

// Drag and drop functionality
uploadSection.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadSection.classList.add('dragover');
});

uploadSection.addEventListener('dragleave', () => {
    uploadSection.classList.remove('dragover');
});

uploadSection.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadSection.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileUpload(files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
    }
});

function handleFileUpload(file) {
    if (!file.type.startsWith('image/')) {
        showError('Please select a valid image file');
        return;
    }

    uploadedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        fileName.textContent = file.name;
        previewSection.style.display = 'block';
        updateAnalyzeButton();
        hideError();
    };
    reader.readAsDataURL(file);
}

function updateAnalyzeButton() {
    const analyzeBtn = document.getElementById('analyzeBtn');
    if (selectedAnalysisType && uploadedFile) {
        analyzeBtn.classList.add('active');
    } else {
        analyzeBtn.classList.remove('active');
    }
}

function showError(message) {
    const errorDiv = document.getElementById('errorMessage');
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
}

function hideError() {
    const errorDiv = document.getElementById('errorMessage');
    errorDiv.style.display = 'none';
}

function showLoading() {
    document.getElementById('loadingSection').style.display = 'block';
    document.getElementById('resultsSection').style.display = 'none';
    hideError();
}

function hideLoading() {
    document.getElementById('loadingSection').style.display = 'none';
}

// Analysis function
document.getElementById('analyzeBtn').addEventListener('click', async () => {
    if (!selectedAnalysisType || !uploadedFile) return;

    showLoading();

    try {
        const formData = new FormData();
        formData.append('image', uploadedFile);

        const endpoint = selectedAnalysisType === 'classification' ? '/classify' : '/segment';
        const response = await fetch(`${API_BASE_URL}${endpoint}`, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            showResults(data);
        } else {
            throw new Error(data.error || 'Analysis failed');
        }
    } catch (error) {
        console.error('Error:', error);
        showError(`Analysis failed: ${error.message}`);
    } finally {
        hideLoading();
    }
});

function showResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    const resultsTitle = document.getElementById('resultsTitle');
    const resultsContent = document.getElementById('resultsContent');

    if (selectedAnalysisType === 'classification') {
        resultsTitle.textContent = '🔍 Classification Results';
        
        let resultItems = '';
        data.results.forEach(result => {
            const icon = getClassIcon(result.class);
            resultItems += `
                <div class="result-item">
                    <span class="result-label">${icon} ${result.class}</span>
                    <span class="result-confidence">${result.confidence.toFixed(1)}%</span>
                </div>
            `;
        });

        resultsContent.innerHTML = `
            ${resultItems}
            <div class="success-highlight">
                <h4 style="color: #27ae60; margin-bottom: 10px;">🎯 Predicted: ${data.predicted_class}</h4>
                <p style="color: #2c3e50;">Confidence: ${data.max_confidence.toFixed(1)}%</p>
                <p style="color: #7f8c8d; margin-top: 5px;">Please consult with a medical professional for proper diagnosis.</p>
            </div>
        `;
    } else {
        resultsTitle.textContent = '🔬 Segmentation Results';
        resultsContent.innerHTML = `
            <div class="segmentation-result">
                <div class="image-container">
                    <h4>Original Image</h4>
                    <img src="${data.original_image}" class="result-image" alt="Original">
                </div>
                <div class="image-container">
                    <h4>Tumor Mask</h4>
                    <img src="${data.mask_image}" class="result-image" alt="Mask">
                </div>
                <div class="image-container">
                    <h4>Overlay Result</h4>
                    <img src="${data.overlay_image}" class="result-image" alt="Overlay">
                </div>
            </div>
            <div class="success-highlight">
                <h4 style="color: #27ae60; margin-bottom: 10px;">✅ Segmentation Complete</h4>
                <p style="color: #2c3e50;"><strong>Tumor Area:</strong> ${data.tumor_area_percentage.toFixed(1)}% of image</p>
                <p style="color: #2c3e50;"><strong>Tumor Detected:</strong> ${data.tumor_detected ? 'Yes' : 'No'}</p>
                <p style="color: #8d7f7fff; margin-top: 5px;">Tumor boundaries have been identified and highlighted in blue.</p>
            </div>
        `;
    }

    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function getClassIcon(className) {
    switch(className) {
        case 'Glioma': return '🎯';
        case 'Meningioma': return '🧠';
        case 'Pituitary': return '🔬';
        case 'No Tumor': return '✅';
        case 'Tumor': return '⚠️';
        default: return '❓';
    }
}

// Check server health on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        console.log('Server status:', data);
    } catch (error) {
        console.warn('Server connection failed:', error);
        showError('Unable to connect to AI server. Please ensure the backend is running.');
    }
});