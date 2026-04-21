import base64
import io
import threading

import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import tf_keras
from tf_keras.models import load_model

predict_lock = threading.Lock()

# global variables
labels = {
    0: 'book',
    1: 'chair',
    2: 'clothes',
    3: 'computer',
    4: 'drink',
    5: 'drum',
    6: 'family',
    7: 'football',
    8: 'go',
    9: 'hat',
    10: 'hello',
    11: 'kiss',
    12: 'like',
    13: 'play',
    14: 'school',
    15: 'street',
    16: 'table',
    17: 'university',
    18: 'violin',
    19: 'wall'
}

# settings (global so SocketIO handlers can access them)
dim = (224, 224)
frames = 10
channels = 3
model_path = './model/WLASL20c_model.h5'
threshold = .35  # lowered from 0.50 for better recall

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Prevent browser from caching templates/JS
@app.after_request
def no_cache(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

# load model at startup
model = load_model(model_path)


@app.route('/', methods=['POST', 'GET'])
def index():
    import time
    return render_template('index.html', ver=int(time.time()))


@socketio.on('image')
def image(data_image):
    try:
        # define empty buffer
        frame_buffer = np.empty((0, *dim, channels))

        # unpack request
        for data in data_image:
            # robustly split on comma regardless of data URI header length
            if ',' not in data:
                print('[ERROR] Frame data has no comma separator')
                return
            b64_str = data.split(',', 1)[1]
            img_bytes = base64.b64decode(b64_str)
            img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
            # converting RGB to BGR (opencv standard)
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            # process the frame
            frame_res = cv2.resize(frame, dim)
            frame_res = frame_res / 255.0
            # append the frame to buffer
            frame_resh = np.reshape(frame_res, (1, *frame_res.shape))
            frame_buffer = np.append(frame_buffer, frame_resh, axis=0)

        frame_buffer_resh = frame_buffer.reshape(1, *frame_buffer.shape)
        # Guard: skip prediction if buffer doesn't have exactly 10 frames
        if frame_buffer_resh.shape[1] != frames:
            print(f'[WARN] Got {frame_buffer_resh.shape[1]} frames, expected {frames} — skipping')
            return
        # model prediction (locked to prevent concurrent TF calls)
        print(f'[INFO] Running prediction on buffer shape {frame_buffer_resh.shape}')
        with predict_lock:
            predictions = model.predict(frame_buffer_resh, verbose=0)[0]
        # get the best prediction
        best_pred_idx = np.argmax(predictions)
        acc_best_pred = predictions[best_pred_idx]
        # check mislabeling
        if acc_best_pred > threshold:
            gloss = labels[best_pred_idx]
        else:
            gloss = 'none'
        print(f'[PRED] {labels[best_pred_idx]} ({acc_best_pred:.2f}) -> {gloss}')
        # emit the predicted gloss and confidence to the client
        emit('response_back', f'{gloss.upper()}:{acc_best_pred:.2f}')

    except Exception as e:
        import traceback
        print(f'[ERROR] image handler crashed: {e}')
        traceback.print_exc()




if __name__ == '__main__':
    # start application
    socketio.run(app=app, host='127.0.0.1', port=5000, allow_unsafe_werkzeug=True)
