# Bengali Sign Language Recognition System

![Project Preview](./media/webapp.gif)

## 🌟 Overview
This project implements a **Real-time Bengali Sign Language (BdSL) Recognition System**. It leverages deep learning techniques to translate sign language gestures into Bengali text, providing an accessible communication bridge. The system includes both a real-time terminal demo and a modern, interactive web application.

## 🚀 Features
- **Real-time Recognition**: Low-latency detection of Bengali signs using computer vision.
- **Web Interface**: A premium, responsive web dashboard built with Flask and SocketIO for seamless user experience.
- **Bengali Translation**: Automatically maps detected signs to their corresponding Bengali words and emojis.
- **High Accuracy**: Optimized models trained on common sign vocabularies.
- **Visual Feedback**: Real-time confidence scores and detection history.

## 🛠️ Tech Stack
- **Deep Learning**: TensorFlow, Keras
- **Computer Vision**: OpenCV
- **Backend**: Flask, Flask-SocketIO
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript
- **Data Handling**: NumPy, Pandas

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/sardarbikram07/bengali-sign-language.git
cd bengali-sign-language
```

### 2. Set up Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Dataset Preparation
The system is designed to work with the WLASL structure. Place your dataset in the `data/` folder following this hierarchy:
```text
data/
├── train/
├── val/
└── test/
```
*(Refer to `data/readme.txt` for more details on directory structure.)*

## 🎮 Usage

### Running the Web Application
The web app provides the most user-friendly way to interact with the system.
```bash
cd "web app"
python server.py
```
Open your browser and navigate to `http://127.0.0.1:5000`.

### Real-time Terminal Demo
For a quick command-line based demo:
```bash
cd "real-time demo"
python demo.py
```

### Training the Model
To train the model on your own dataset:
```bash
python train_model.py
```

## 📊 Results & Models
The system currently supports 20 core Bengali signs including:
- **Education**: School (স্কুল), University (বিশ্ববিদ্যালয়)
- **Common Objects**: Book (বই), Chair (চেয়ার), Computer (কম্পিউটার)
- **Daily Actions**: Drink (পানীয়), Play (খেলা), Go (যাও)
- **Greetings**: Hello (হ্যালো)

| Dataset | Accuracy |
|---------|----------|
| 20 Signs (Custom) | ~63% |
| 100 Signs | ~34% |

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Acknowledgements
- [WLASL Dataset](https://dxli94.github.io/WLASL/) for the base architecture.
- Research contributors in the field of Bengali Sign Language recognition.
