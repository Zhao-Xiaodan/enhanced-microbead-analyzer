# 🔬 Enhanced Microbead Density Analyzer

A cutting-edge Streamlit web application for analyzing microbead density in microscopy images using **Intelligent Hybrid Analysis** that combines CNN models with enhanced Blob DoG detection.

## 🚀 New Features (Enhanced Version)

### 🧠 Intelligent Hybrid Analysis
- **Smart Decision Logic**: Automatically chooses between CNN and Blob DoG based on density
- **Dual Recording**: Both CNN and Blob DoG results stored for comparison
- **Configurable Threshold**: Default 800 beads/mm² switch point
- **Optimal Visualization**: Uses best method results for plots and heatmaps
- **Complete Transparency**: Decision log included in downloadable results

### ⭕ Enhanced Blob DoG Detection
- **Circle Outlines Only**: Minimal interference with bead visibility
- **Optimized Parameters**: σ=8, threshold=0.02, rules: 3-5:3, 5+:7
- **Smart Labeling**: Radius and bead count labels with adaptive positioning
- **Crop Grid Reference**: Clear position markers (r0c0 format)
- **Color-Coded Detection**: Different colors for single beads vs clusters

### 📊 Advanced Visualizations
- **Natural Sorting**: Intuitive image ordering (2X before 10X)
- **Hybrid Comparison Plots**: CNN vs Blob DoG scatter plots
- **Enhanced Heatmaps**: Adaptive grid layouts with proper scaling
- **Decision Summaries**: Clear breakdown of method selection per image
- **Consistent Styling**: Unified design across all plot types

## 🎯 Three Analysis Methods

### 1. 🧠 Intelligent Hybrid Analysis (Recommended)
- **Best of Both Worlds**: Combines CNN speed with Blob DoG accuracy
- **Workflow**: CNN first → Smart threshold check → Blob DoG if needed
- **Benefits**: Fast for high-density, accurate for low-density samples
- **Output**: Complete dual-method results with automatic selection

### 2. 🔬 Enhanced Blob DoG Detection
- **Computer Vision Approach**: Traditional blob detection with modern enhancements
- **Features**: Circle outlines, optimized parameters, smart labeling
- **Best For**: Low-density samples, detailed bead counting, research validation
- **Output**: Precise bead locations with visual confirmation

### 3. 🤖 CNN Deep Learning
- **Neural Network Approach**: Fast density estimation using trained models
- **Features**: Multiple architecture support, automatic detection
- **Best For**: High-density samples, batch processing, speed requirements
- **Output**: Rapid density predictions with confidence metrics

## 🔧 Technical Enhancements

### Model Architecture Support
- **Multiple CNN Architectures**: [16,32,64], [32,64,128], [64,128,256]
- **Automatic Detection**: Architecture auto-detected from model files
- **Hybrid-Ready**: Seamless integration between CNN and Blob DoG
- **Flexible Loading**: Support for various model formats and sizes

### Advanced Preprocessing
- **Polynomial Background Removal**: Degree-2 polynomial fitting with edge exclusion
- **CLAHE Enhancement**: Contrast-limited adaptive histogram equalization
- **Smart Crop Sampling**: Center-focused sampling with configurable grids
- **Quality Filtering**: Automatic exclusion of dark/empty regions

### Enhanced User Experience
- **Progress Tracking**: Real-time progress bars with status updates
- **Smart Defaults**: Hybrid analysis as default method
- **Configurable Parameters**: Threshold, grid size, sampling ratio controls
- **Comprehensive Downloads**: Complete analysis packages with all assets

## 📥 Download Packages Include

### 📊 Data Files
- **Enhanced Results CSV**: Complete analysis data with method indicators
- **Summary Statistics CSV**: Per-image statistics and metrics
- **Hybrid Analysis Log**: Decision logic and threshold comparisons (hybrid only)

### 🖼️ Visualizations
- **Enhanced Boxplots**: Linear and log-scale density distributions
- **Density Heatmaps**: Spatial distribution maps with proper scaling
- **Comparison Plots**: CNN vs Blob DoG scatter plots (hybrid only)
- **Method Decision Charts**: Visual breakdown of analysis choices

### 🎯 Labeled Images
- **Circle Outline Images**: Blob DoG detection results with minimal interference
- **Position Labels**: Clear crop grid references and bead counts
- **Color-Coded Results**: Different colors for single beads vs clusters

### 📝 Documentation
- **Analysis Report**: Comprehensive markdown report with methodology
- **Technical Details**: Model architecture, parameters, and processing info
- **Usage Statistics**: Processing time, method breakdown, quality metrics

## 🚀 Usage Workflow

1. **Upload Images**: Support for PNG, JPG, TIF formats
2. **Select Method**: Choose Hybrid (recommended), Blob DoG, or CNN
3. **Configure Settings**: Adjust thresholds, grid size, sampling parameters
4. **Process & Analyze**: Real-time progress with method selection feedback
5. **Review Results**: Interactive visualizations and detailed statistics
6. **Download Package**: Complete analysis bundle with all assets

## 📊 Performance Features

### Hybrid Intelligence Benefits
- **Speed**: ⚡ CNN analysis for high-density regions (fast)
- **Accuracy**: 🎯 Blob DoG analysis for low-density regions (precise)
- **Efficiency**: 🔄 Automatic method selection (optimal)
- **Transparency**: 📋 Complete dual-method recording (research-grade)

### Computational Optimizations
- **Center Sampling**: Focus on representative regions for efficiency
- **Smart Caching**: Model loading optimization with Streamlit caching
- **Batch Processing**: Multiple image handling with progress tracking
- **Memory Management**: Efficient image processing and result storage

## 🔬 Research Applications

Developed for NUS microbead density analysis research with applications in:
- **Microfluidics Research**: Particle concentration studies
- **Biomedical Applications**: Cell counting and density analysis
- **Materials Science**: Particle distribution characterization
- **Quality Control**: Manufacturing process validation

## 🌐 Deployment

- **Platform**: Hugging Face Spaces
- **Framework**: Streamlit with PyTorch backend
- **GPU Support**: CUDA acceleration when available
- **Public Access**: Demo version for research collaboration

## 🛠️ Technical Stack

- **Deep Learning**: PyTorch with custom CNN architectures
- **Computer Vision**: OpenCV + scikit-image for blob detection
- **Preprocessing**: Polynomial background removal + CLAHE
- **Visualization**: Matplotlib + Seaborn with custom enhancements
- **Interface**: Streamlit with responsive design
- **Data**: Pandas with natural sorting and smart formatting

---

**🔬 Enhanced Microbead Analyzer** | Built with Intelligent Hybrid Analysis | 🚀 Powered by Hugging Face Spaces