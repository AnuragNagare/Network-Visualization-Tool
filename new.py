from flask import Flask, render_template, request, jsonify
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import io
import base64
import os
import traceback

app = Flask(__name__)

# Define CNN model
class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x, return_activations=False):
        activations = {}
        
        # Conv1
        x = self.conv1(x)
        if return_activations:
            activations['conv1'] = x.clone()
        x = F.relu(x)
        
        # Conv2
        x = self.conv2(x)
        if return_activations:
            activations['conv2'] = x.clone()
        x = F.relu(x)
        
        # Pooling
        x = F.max_pool2d(x, 2)
        if return_activations:
            activations['pool'] = x.clone()
        
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        
        # FC1
        x = self.fc1(x)
        if return_activations:
            activations['fc1'] = x.clone()
        x = F.relu(x)
        
        x = self.dropout2(x)
        
        # Output
        x = self.fc2(x)
        if return_activations:
            activations['output'] = x.clone()
        
        if return_activations:
            return x, activations
        return x

def train_model():
    """Train the model on MNIST dataset"""
    print("Training model on MNIST dataset...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Download and load MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Train for 3 epochs
    model.train()
    for epoch in range(3):
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/3 [{batch_idx * len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.4f}')
        
        avg_loss = total_loss / len(train_loader)
        print(f'Epoch {epoch+1}/3 completed. Average Loss: {avg_loss:.4f}')
    
    # Save model
    torch.save(model.state_dict(), 'mnist_model.pth')
    print("Model trained and saved!")
    return model

def load_model():
    """Load or train model"""
    model = DigitCNN()
    if os.path.exists('mnist_model.pth'):
        print("Loading pre-trained model...")
        model.load_state_dict(torch.load('mnist_model.pth', map_location='cpu'))
    else:
        print("No pre-trained model found. Training new model...")
        model = train_model()
    model.eval()
    return model

# Initialize model
model = load_model()

def preprocess_image(image_data):
    """Preprocess the base64 image data"""
    try:
        # Handle both with and without data URL prefix
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to grayscale
        image = image.convert('L')
        
        # Resize to 28x28
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Invert colors (MNIST has white digits on black background)
        image = ImageOps.invert(image)
        
        # Convert to array and normalize
        img_array = np.array(image).astype('float32') / 255.0
        
        return img_array
    except Exception as e:
        print(f"Error in preprocess_image: {e}")
        traceback.print_exc()
        raise

def create_visualization(img_array, activations, prediction, probabilities):
    """Create comprehensive visualization"""
    try:
        fig = plt.figure(figsize=(10, 10))
        gs = fig.add_gridspec(4, 5, hspace=0.5, wspace=0.3)
        
        # 1. Original Input
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(img_array, cmap='gray_r')
        ax1.set_title('📥 INPUT\n28x28 pixels', fontsize=11, fontweight='bold', pad=10)
        ax1.axis('off')
        ax1.add_patch(plt.Rectangle((-0.5, -0.5), 28, 28, fill=False, edgecolor='#3498db', linewidth=3))
        
        # 2. First Conv Layer - Show multiple filters
        conv1_activations = activations['conv1'].detach().numpy()[0]
        
        # Show 12 individual filters in available grid space
        # Grid is 4 rows x 5 cols, we'll use positions smartly
        filter_positions = [
            # Row 0: columns 1-4 (4 filters)
            (0, 1), (0, 2), (0, 3), (0, 4),
            # Row 1: columns 0-4 (5 filters)
            (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
            # Row 2: columns 1-3 (3 filters)
            (2, 1), (2, 2), (2, 3)
        ]
        
        for i in range(min(12, len(filter_positions))):
            row, col = filter_positions[i]
            ax = fig.add_subplot(gs[row, col])
            if i < conv1_activations.shape[0]:
                ax.imshow(conv1_activations[i], cmap='viridis')
                ax.set_title(f'Filter {i+1}', fontsize=8)
            ax.axis('off')
        
        # Title for conv1
        ax_title = fig.add_subplot(gs[0:2, 0])
        ax_title.text(0.5, 1.1, '🔍 CONV LAYER 1\nEdge Detection\n32 filters', 
                      ha='center', va='top', fontsize=11, fontweight='bold',
                      transform=ax_title.transAxes)
        ax_title.axis('off')
        
        # 3. Second Conv Layer
        ax3 = fig.add_subplot(gs[2, 0:2])
        conv2_activations = activations['conv2'].detach().numpy()[0]
        
        n_show = 16
        grid_size = 4
        combined = np.zeros((24 * grid_size, 24 * grid_size))
        for i in range(grid_size):
            for j in range(grid_size):
                idx = i * grid_size + j
                if idx < min(n_show, conv2_activations.shape[0]):
                    combined[i*24:(i+1)*24, j*24:(j+1)*24] = conv2_activations[idx]
        
        ax3.imshow(combined, cmap='plasma')
        ax3.set_title('🎯 CONV LAYER 2\nPattern Recognition\n64 filters (showing 16)', 
                      fontsize=11, fontweight='bold', pad=10)
        ax3.axis('off')
        
        # 4. Pooling Layer
        ax4 = fig.add_subplot(gs[2, 2])
        pool_activations = activations['pool'].detach().numpy()[0]
        avg_pool = np.mean(pool_activations, axis=0)
        ax4.imshow(avg_pool, cmap='coolwarm')
        ax4.set_title('⬇️ MAX POOLING\nDimensionality\nReduction', 
                      fontsize=11, fontweight='bold', pad=10)
        ax4.axis('off')
        
        # 5. Fully Connected Layer
        ax5 = fig.add_subplot(gs[2, 3:5])
        fc1_activations = activations['fc1'].detach().numpy()[0]
        fc1_reshaped = fc1_activations.reshape(8, 16)
        im5 = ax5.imshow(fc1_reshaped, cmap='inferno', aspect='auto')
        ax5.set_title('🔗 FULLY CONNECTED\nHigh-level Features\n128 neurons', 
                      fontsize=11, fontweight='bold', pad=10)
        ax5.axis('off')
        plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
        
        # 6. Output Probabilities
        ax6 = fig.add_subplot(gs[3, 0:3])
        colors_bar = ['#2ecc71' if i == prediction else '#e74c3c' if probabilities[i] > 0.1 else '#95a5a6' 
                      for i in range(10)]
        bars = ax6.barh(range(10), probabilities, color=colors_bar, edgecolor='black', linewidth=1.5)
        ax6.set_yticks(range(10))
        ax6.set_yticklabels([f'  {i}  ' for i in range(10)], fontsize=12, fontweight='bold')
        ax6.set_xlabel('Confidence Score', fontsize=10, fontweight='bold')
        ax6.set_title('📊 OUTPUT PROBABILITIES', fontsize=11, fontweight='bold', pad=10)
        ax6.invert_yaxis()
        ax6.set_xlim([0, 1])
        ax6.grid(axis='x', alpha=0.3, linestyle='--')
        
        # Add percentage labels on bars
        for i, (bar, prob) in enumerate(zip(bars, probabilities)):
            if prob > 0.05:
                ax6.text(prob + 0.02, i, f'{prob:.1%}', 
                        va='center', fontsize=9, fontweight='bold')
        
        # 7. Final Prediction Display
        ax7 = fig.add_subplot(gs[3, 3:5])
        ax7.text(0.5, 0.65, '🎯', ha='center', va='center', fontsize=60,
                 transform=ax7.transAxes)
        ax7.text(0.5, 0.4, f'{prediction}', ha='center', va='center', 
                 fontsize=80, fontweight='bold', color='#2ecc71',
                 transform=ax7.transAxes)
        ax7.text(0.5, 0.15, f'{probabilities[prediction]:.1%} confident', 
                 ha='center', va='center', fontsize=16, color='#34495e',
                 transform=ax7.transAxes)
        ax7.axis('off')
        ax7.set_facecolor('#ecf0f1')
        
        # Overall title
        fig.suptitle('🧠 Neural Network Processing Pipeline - Layer by Layer Breakdown', 
                     fontsize=16, fontweight='bold', y=0.98)
        
        # Convert to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='white')
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close()
        
        return image_base64
    except Exception as e:
        print(f"Error in create_visualization: {e}")
        traceback.print_exc()
        raise

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data
        data = request.get_json()
        
        # Debug: Print received data keys
        print(f"Received data keys: {data.keys() if data else 'None'}")
        
        if not data or 'image' not in data:
            return jsonify({
                'success': False,
                'error': 'No image data received'
            }), 400
        
        image_data = data['image']
        
        # Debug: Print first 100 chars of image data
        print(f"Image data preview: {image_data[:100] if len(image_data) > 100 else image_data}")
        
        # Preprocess image
        img_array = preprocess_image(image_data)
        
        # Convert to tensor
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
        
        # Normalize (same as training)
        img_tensor = (img_tensor - 0.1307) / 0.3081
        
        # Get prediction and activations
        with torch.no_grad():
            output, activations = model(img_tensor, return_activations=True)
            probabilities = F.softmax(output, dim=1).numpy()[0]
            prediction = int(np.argmax(probabilities))
        
        print(f"Prediction: {prediction}, Confidence: {probabilities[prediction]:.4f}")
        
        # Create visualization
        viz_base64 = create_visualization(img_array, activations, prediction, probabilities)
        
        # Prepare response
        response = {
            'success': True,
            'prediction': prediction,
            'confidence': float(probabilities[prediction]),
            'probabilities': probabilities.tolist(),
            'visualization': viz_base64
        }
        
        return jsonify(response)
    
    except Exception as e:
        error_msg = str(e)
        print(f"Error in /predict: {error_msg}")
        traceback.print_exc()
        
        return jsonify({
            'success': False,
            'error': error_msg
        }), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
