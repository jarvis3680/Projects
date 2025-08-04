from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 載入模型
model = load_model("cat_dog_cnn.h5")

# 分類標籤
classes = ['Cat', 'Dog']

# 首頁
@app.route('/')
def index():
    return render_template('index.html')

# 上傳圖片並進行預測
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "❌ 沒有檔案上傳"
    
    file = request.files['file']
    if file.filename == '':
        return "❌ 檔案名稱為空"

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # 圖片預處理
        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # 模型預測
        pred = model.predict(img_array)
        result = classes[int(pred[0][0] > 0.5)]

        return render_template('index.html', filename=file.filename, prediction=result)

# 顯示圖片
@app.route('/display/<filename>')
def display_image(filename):
    return f'<img src="/static/uploads/{filename}" width="300">'
    
if __name__ == '__main__':
    app.run(debug=True)

# source venv/bin/activate
# python app.py runserver
