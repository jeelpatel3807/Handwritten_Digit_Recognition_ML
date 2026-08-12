# 🔢 Handwritten Digit Recognition ML

A complete machine learning and web application project that trains a Multi-Layer Perceptron (MLP) Neural Network on the MNIST dataset and provides an interactive web interface to draw or upload digits for real-time recognition.

---

## 🚀 Key Features

*   **Interactive Web UI**: Draw numbers (0-9) on a clean, modern canvas interface, or upload images directly.
*   **Real-time Recognition**: Instant predictions with confidence scores returned from the Flask backend.
*   **Fully Preprocessed Pipeline**: Auto-scales and converts user drawings (grayscale, 28x28 resize, color inversion, and normalization) to match the exact format of the MNIST training dataset.
*   **Scikit-Learn Classifier**: Trained using a Multi-Layer Perceptron (MLP) Neural Network.
*   **Visual Validation**: Automatically generates and saves a visual testing plot (`sample_predictions.png`) upon training.

---

## 🛠️ Tech Stack & Dependencies

*   **Machine Learning**: `scikit-learn` (MLPClassifier), `numpy`, `joblib`
*   **Backend Server**: `Flask` (Python)
*   **Image Processing**: `Pillow` (PIL)
*   **Frontend**: HTML5 Canvas, Vanilla JS, CSS (Modern Dark Mode using the Inter font family)
*   **Visualization**: `matplotlib`

---

## 📁 Project Structure

```text
Handwritten Digit Recognition ML/
│
├── templates/
│   └── index.html            # Web interface layout, styles, and canvas interaction JS
│
├── app.py                    # Flask server, API endpoints, and PIL preprocessing pipeline
├── train.py                  # Model training script (fetches MNIST, trains MLP, evaluates, and saves model)
├── requirements.txt          # Python project dependencies
├── mnist_model.pkl           # Saved Scikit-Learn trained model (generated after training)
└── sample_predictions.png    # Validation visual plot (generated after training)
```

---

## ⚙️ Installation & Setup

Follow these steps to set up the project locally:

### 1. Clone/Open the Project Directory
Ensure you are in the project's root folder:
```bash
cd "Handwritten Digit Recognition ML"
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
Create and activate a virtual environment to manage dependencies cleanly:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the `requirements.txt` file:
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

### Step 1: Train the Model
Run the training script to fetch the MNIST dataset from OpenML, train the neural network, evaluate its accuracy, and save the binary model file:
```bash
python train.py
```
*   This will save the trained model as `mnist_model.pkl`.
*   It also generates `sample_predictions.png` showing predictions on the test dataset.
*   *Expected accuracy is typically between 96% and 98% with the default settings.*

### Step 2: Run the Web Server
Launch the Flask development server:
```bash
python app.py
```
Once started, open your web browser and navigate to:
```text
http://127.0.0.1:5000
```

### Step 3: Test and Draw!
*   Use your mouse or touch screen to draw a digit in the main white box.
*   Click **Predict Digit** to let the model run.
*   Alternatively, click **Choose File** to upload an image of a digit.

---

## 🧠 How It Works (The Pipeline)

### 1. Model Architecture
The network is an MLP (Multi-Layer Perceptron) built using Scikit-Learn's `MLPClassifier`:
*   **Input Layer**: 784 nodes (corresponding to the $28 \times 28$ pixels of an MNIST image).
*   **Hidden Layers**: One hidden layer containing 128 neurons with ReLU activation.
*   **Optimizer**: Adam solver with an initial learning rate of `0.01`.
*   **Data Split**: 90% training data, 10% validation data.

### 2. Canvas Image Preprocessing
Before feeding an image drawn on the $280 \times 280$ HTML canvas (or uploaded) to the model, `app.py` processes it through the following pipeline:
1.  **Grayscale Conversion**: Converts the RGB canvas/image into a single 8-bit grayscale channel.
2.  **Resize**: Uses Lanzcos interpolation to resize the image down to exactly $28 \times 28$ pixels.
3.  **Color Inversion**: The HTML canvas uses black ink on a white background. MNIST is formatted with white ink on a black background, so colors are inverted.
4.  **Normalization**: Divides all pixel values by `255.0` to bring the range to `[0.0, 1.0]`.
5.  **Flattening**: Flattens the $28 \times 28$ matrix into a $1 \times 784$ array to match the input layer of the MLP.
