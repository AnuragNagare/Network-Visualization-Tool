# 🧠 Neural Network Visualization Tool

An **interactive web application** that visualizes how a Convolutional Neural Network (CNN) processes handwritten digits in real-time. Perfect for learning, teaching, and understanding deep learning concepts.

## ✨ Features

- 🎨 **Interactive Canvas** - Draw digits directly in your browser
- 🔍 **Layer-by-Layer Visualization** - See exactly how each neural network layer processes your input
- 📊 **Real-Time Predictions** - Instant digit recognition with confidence scores
- 🎥 **Animation Support** - Animate the data flow through network layers
- 📱 **Mobile Friendly** - Touch support for tablets and smartphones
- 🚀 **Production Ready** - Fully optimized and deployable
- 📈 **Probability Heatmaps** - Visual breakdown of model confidence for each digit

## 🎯 How It Works

1. Draw a digit (0-9) on the canvas
2. Click "Analyze" to send it to the neural network
3. Watch the visualization showing:
   - **Input Layer**: Your drawing (28×28 pixels)
   - **Conv Layer 1**: Edge detection (32 filters)
   - **Conv Layer 2**: Pattern recognition (64 filters)
   - **Pooling Layer**: Dimensionality reduction
   - **Fully Connected**: High-level features (128 neurons)
   - **Output Layer**: Final prediction with confidence scores

## 🛠️ Tech Stack

### Backend
- **Python 3.8+**
- **Flask** - Web framework
- **PyTorch** - Deep learning framework
- **Matplotlib** - Visualization
- **PIL** - Image processing
- **NumPy** - Numerical computing

### Frontend
- **Vanilla JavaScript** - No frameworks needed
- **HTML5 Canvas** - Drawing interface
- **CSS3** - Responsive styling

### Machine Learning
- **CNN Architecture**: Conv2D → ReLU → Conv2D → ReLU → MaxPool → FC → Output
- **Dataset**: MNIST (70,000 handwritten digits)
- **Accuracy**: ~98% after 3 epochs

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/neural-network-visualization.git
   cd neural-network-visualization
   ```

2. **Create virtual environment** (optional but recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python new.py
   ```

5. **Open in browser**
   ```
   http://localhost:5000
   ```

## 📁 Project Structure

```
Neural Network Visualization/
├── new.py                          # Main Flask application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── mnist_model.pth                 # Pre-trained model weights
├── templates/
│   └── index.html                  # Main HTML template
├── static/
│   ├── js/
│   │   └── draw.js                # Canvas drawing logic
│   └── css/
│       └── style.css              # Styling
└── data/
    └── MNIST/
        └── raw/                    # MNIST dataset
```

## 🚀 Usage

### Basic Workflow

1. **Draw a digit** on the canvas using your mouse or touch
2. **Click "Analyze"** to get predictions
3. **View results**:
   - Predicted digit
   - Confidence percentage
   - Per-digit probability distribution
   - Complete layer-by-layer visualization

### Clear Canvas
Click the **"Clear"** button to reset and draw again

### Generate Animation
Click **"Animate"** to see a frame-by-frame breakdown of how data flows through each layer

## 🧠 Training the Model

The model trains automatically on first run if pre-trained weights don't exist:

```python
python new.py
# Model will train for 3 epochs on MNIST dataset (~98% accuracy)
# Weights saved to mnist_model.pth for future use
```

To retrain from scratch:
```bash
rm mnist_model.pth
python new.py
```

## 📊 API Endpoints

### POST `/predict`
Analyzes a drawn digit and returns prediction with visualization

**Request**:
```json
{
  "image": "data:image/png;base64,..."
}
```

**Response**:
```json
{
  "success": true,
  "prediction": 7,
  "confidence": 0.99,
  "probabilities": [0.001, 0.002, ..., 0.99],
  "visualization": "base64_encoded_image"
}
```

## 🎓 Educational Use

This project is perfect for:
- **Learning** neural networks and deep learning
- **Teaching** CNN architectures
- **Understanding** how AI models work
- **Demonstrations** in presentations
- **Portfolio projects** for ML careers

## 🔧 Customization

### Change Model Architecture
Edit the `DigitCNN` class in `new.py`:
```python
class DigitCNN(nn.Module):
    def __init__(self):
        # Modify layers here
        pass
```

### Use Different Dataset
Replace MNIST with your own:
```python
train_dataset = datasets.FashionMNIST('./data', train=True, download=True, transform=transform)
```

### Adjust Training Parameters
```python
epochs = 5  # Increase from 3
batch_size = 128  # Increase from 64
learning_rate = 0.001  # Modify optimizer lr
```

## 🌐 Deployment

### Deploy on Heroku
1. Create `Procfile`:
   ```
   web: gunicorn new:app
   ```

2. Deploy:
   ```bash
   heroku login
   heroku create your-app-name
   git push heroku main
   ```

### Deploy on AWS/Google Cloud
1. Use Docker:
   ```bash
   docker build -t nn-viz .
   docker run -p 5000:5000 nn-viz
   ```

2. Push to cloud registry and deploy

## 📋 Requirements

See `requirements.txt`:
```
Flask==2.3.0
torch==2.0.0
torchvision==0.15.0
numpy==1.24.0
Pillow==9.5.0
matplotlib==3.7.0
```

## 🐛 Troubleshooting

### Port 5000 already in use
```bash
# Change port in new.py
app.run(port=5001)
```

### CUDA not available (GPU)
The app automatically falls back to CPU - no changes needed

### Model training is slow
- Use GPU (CUDA): Install `torch` with CUDA support
- Reduce `batch_size` in code
- Reduce number of `epochs`

## 📝 License

This project is open source and available under the [MIT License](LICENSE)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 👨‍💻 Author

Your Name - Full Stack AI/ML Developer

## 🙏 Acknowledgments

- MNIST Dataset by Yann LeCun
- PyTorch team for excellent deep learning framework
- Flask community for the lightweight web framework
- All contributors and users!

## 📞 Support

Have questions or issues? 
- Open an issue on GitHub
- Check existing issues for solutions
- Email: your.email@example.com

---

**⭐ If you found this project helpful, please star it on GitHub!**

Made with ❤️ for the AI/ML community
