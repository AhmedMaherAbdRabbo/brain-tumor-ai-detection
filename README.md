# 🧠 Brain Tumor Detection & Segmentation

> **A comprehensive deep learning solution for brain tumor detection and segmentation using ResNet-18 and U-Net architectures with an interactive web deployment interface.**

## 🎯 Project Overview

This project provides an end-to-end medical imaging solution that combines **brain tumor classification** and **precise tumor segmentation** using state-of-the-art deep learning models. The system achieves **92.16% accuracy** in tumor detection using ResNet-18 and delivers **exceptional 99.63% accuracy** in tumor segmentation using U-Net architecture, all deployed through an intuitive web interface. 

### 🔬 Key Features

- **Dual AI Models**: ResNet-18 for classification + U-Net for segmentation
- **Outstanding Performance**: 
  - **92.16%** tumor detection accuracy (ResNet-18)
  - **99.63%** segmentation accuracy (U-Net)
- **Medical-Grade Processing**: Specialized MRI image preprocessing pipeline
- **Interactive Web Interface**: Flask-based deployment with real-time predictions
- **Comprehensive Analysis**: Both binary classification and detailed segmentation
- **Production Ready**: Complete deployment solution with optimized models

## 📊 Dataset Overview

### Classification Dataset
- **Source**: [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
- **Classes**: Yes (Tumor) / No (Healthy)
- **Format**: High-resolution MRI scans
- **Split**: 80% training, 20% testing

### Segmentation Dataset  
- **Source**: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
- **Type**: Pixel-level tumor masks
- **Format**: TIFF images with corresponding masks
- **Split**: 70% training, 15% validation, 15% testing

## 🏗️ Architecture

### AI Pipeline
```mermaid
graph TD
    A[MRI Input Image] --> B[Preprocessing Pipeline]
    B --> C[ResNet-18 Classification]
    B --> D[U-Net Segmentation]
    C --> E[Tumor/No Tumor Prediction]
    D --> F[Pixel-Level Tumor Mask]
    E --> G[Web Interface Display]
    F --> G
    G --> H[Clinical Decision Support]
```

### Technical Stack
- **Classification**: PyTorch + ResNet-18 (Transfer Learning)
- **Segmentation**: TensorFlow/Keras + U-Net Architecture
- **Web Framework**: Flask with responsive HTML/CSS/JS
- **Image Processing**: OpenCV + PIL for medical image handling
- **Deployment**: Production-ready Flask application

## 📁 Project Structure

```
brain_tumor_project/
│
├── 📁 classification/               # ResNet-18 Classification Module
│   ├── train.py
│   └── model_resnet_acc_92.16.pth
│
├── 📁 segmentation/                 # U-Net Segmentation Module  
│   ├── train.py
│   └── brain_tumor_segmentation_unet.h5 
│
├── 📁 deployment/                   # Web Application & User Interface
│   ├── app.py                      # Flask application server
│   ├── 📁 static/                  # Frontend assets
│   │   ├── 📁 css/
│   │   │   └── styles.css
│   │   └── 📁 js/
│   │       └── script.js
│   ├── 📁 templates/               # HTML templates
│   │   └── index.html
│   └── 📁 models/                  # Production model files
│       ├── model_resnet_acc_92.16.pth
│       └── brain_tumor_segmentation_unet.h5
│
├── 📄 requirements.txt             # Python dependencies
├── 📄 README.md                    # Project documentation
└── 📄 LICENSE                      # MIT License
```

## 🎯 Model Performance

### ResNet-18 Classification Results
- **Accuracy**: 92.16%
- **Task**: Binary tumor detection (tumor/no tumor)
- **Architecture**: ResNet-18 with transfer learning
- **Training**: 10 epochs with early convergence


### U-Net Segmentation Results
- **Test Accuracy**: 99.63%
- **Task**: Precise pixel-level tumor boundary delineation
- **Architecture**: Custom U-Net with batch normalization
- **Loss Function**: Binary cross-entropy

## 🎨 Web Interface

### Main Dashboard Features
- **Image Upload**: Drag-and-drop MRI image upload
- **Real-time Analysis**: Instant classification and segmentation
- **Dual Predictions**: 
  - Binary classification (Tumor/Healthy)
  - Pixel-level tumor segmentation overlay
- **Confidence Scores**: Prediction confidence percentages
- **Medical Visualization**: Professional medical image display

### User Experience
- **Intuitive Design**: Medical professional-friendly interface
- **Fast Processing**: Optimized model inference (<2 seconds)
- **Clear Results**: Easy-to-understand visual outputs
- **Export Options**: Save results for clinical documentation

## 🏥 Clinical Applications

### Medical Decision Support
- **Screening Tool**: Rapid initial brain tumor screening
- **Radiologist Assistant**: Support for medical image interpretation
- **Research Platform**: Baseline for medical AI research
- **Educational Tool**: Medical student training resource

### Integration Possibilities
- **PACS Integration**: Picture Archiving and Communication Systems
- **EHR Compatibility**: Electronic Health Record integration
- **Telemedicine**: Remote diagnosis capability
- **Clinical Workflow**: Streamlined radiology workflow enhancement


### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **GPU**: CUDA-compatible GPU recommended for training
- **Storage**: 2GB for models and dependencies

## 🤝 Contributing

Feel free to suggest improvements, fix bugs, or add new features.  
Thanks for your support.

## ⚠️ Medical Disclaimer

**IMPORTANT**: This project is for educational and research purposes only. It is not intended for clinical diagnosis or medical decision-making. Always consult qualified medical professionals for health-related decisions.

## 📞 Contact

**Ahmed Maher Abd Rabbo**
- 💼 [LinkedIn](https://www.linkedin.com/in/ahmed-maherr/)
- 📊 [Kaggle](https://kaggle.com/ahmedmaherabdrabbo)
- 📧 Email: ahmedbnmaher1@gmail.com
- 💻 [GitHub](https://github.com/AhmedMaherAbdRabbo)

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
