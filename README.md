![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3cc20d1151a24fa78679b56714cd9bf1.png)
岩石分类检测数据集 4700张 岩石检测 带标注 voc yolo
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9800e46116374be19f5416b81cb12550.png)

分类名: (图片张数， 标注个数)
. Igneous_ _Basalt: (154， 659)
I gneous_ Diorite: (467， 673)
Igneous_ Granite: (168， 486)
Metamorphic_ Marble: (713， 2002)
Metamorphic_ Quartize: (924， 2029)
Sedimentary_ _Chalk: (409， 1019)
Sedimentary_ coal: (629， 3548)
Sed imentary_ Limestone: (699， 3542)
Sedimentary_ Sandstone: (615， 2127)
总数: (4778， 1 6085)
总类(nc): 9类
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3be5865f31c54b289219988cf370b424.jpeg)


使用YOLOv8来训练你的岩石分类检测数据集。以下是详细的步骤和完整的代码示例。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/94cc6f713068434f9c0a4db201fb1488.png)


### 步骤概述
1. **安装依赖**
2. **准备数据集**
3. **配置YOLOv8**
4. **训练模型**
5. **可视化评估**

### 1. 安装依赖
首先确保你已经安装了必要的库，特别是`ultralytics`库，它是YOLOv8的核心库。

```bash
pip install ultralytics
```

### 2. 准备数据集
假设你的数据集格式符合YOLO的要求，即图像文件夹和对应的标注文件夹。数据集结构应如下所示：

```
datasets/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/
│       ├── img1.jpg
│       ├── img2.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── img1.txt
    │   ├── img2.txt
    │   └── ...
    └── val/
        ├── img1.txt
        ├── img2.jpg
        └── ...
```

每个`.txt`文件对应一张图片，内容格式为：
```
<class_id> <x_center> <y_center> <width> <height>
```
其中，坐标值都是归一化的（范围在0到1之间）。

### 3. 配置YOLOv8
创建一个YAML文件来配置数据集路径和类别信息。例如，创建一个名为`rock_classification.yaml`的文件：

```yaml
train: ../datasets/images/train
val: ../datasets/images/val

nc: 9
names: ['Igneous_Basalt', 'Igneous_Diorite', 'Igneous_Granite', 'Metamorphic_Marble', 'Metamorphic_Quartize', 'Sedimentary_Chalk', 'Sedimentary_coal', 'Sedimentary_Limestone', 'Sedimentary_Sandstone']
```

### 4. 训练模型
编写训练脚本，使用YOLOv8进行训练。以下是完整的训练脚本：



### 解释
1. **加载预训练模型**：我们从预训练的YOLOv8n模型开始。
2. **训练模型**：使用`train`方法进行训练。参数包括数据集配置文件路径、训练轮数、图像大小、批量大小、工作线程数和设备。
3. **评估模型**：使用`val`方法对模型进行评估。
4. **导出模型**：将训练好的模型导出为ONNX格式以便部署。
5. **可视化评估**：使用`predict`方法在验证集上进行预测，并显示和保存结果。

### 运行脚本
保存上述脚本到一个Python文件中，例如`train_rock_classification.py`，然后运行该脚本：

```bash
python train_rock_classification.py
```

这

### 添加VOC格式支持
如果你的数据集也提供了VOC格式的标注，你可以将其转换为YOLO格式。以下是一个简单的脚本来帮助你完成这一任务：

#### VOC到YOLO格式转换脚本

```python
import os
import xml.etree.ElementTree as ET
from PIL import Image

def convert_voc_to_yolo(voc_dir, yolo_dir):
    if not os.path.exists(yolo_dir):
        os.makedirs(yolo_dir)

    class_mapping = {
        'Igneous Basalt': 0,
        'Igneous Diorite': 1,
        'Igneous Granite': 2,
        'Metamorphic Marble': 3,
        'Metamorphic Quartize': 4,
        'Sedimentary Chalk': 5,
        'Sedimentary coal': 6,
        'Sedimentary Limestone': 7,
        'Sedimentary Sandstone': 8
    }

    for filename in os.listdir(voc_dir):
        if filename.endswith('.xml'):
            tree = ET.parse(os.path.join(voc_dir, filename))
            root = tree.getroot()
            
            image_filename = root.find('filename').text
            image_path = os.path.join(os.path.dirname(voc_dir), 'images', image_filename)
            img = Image.open(image_path)
            width, height = img.size
            
            with open(os.path.join(yolo_dir, os.path.splitext(filename)[0] + '.txt'), 'w') as f:
                for obj in root.findall('object'):
                    class_name = obj.find('name').text
                    bndbox = obj.find('bndbox')
                    xmin = float(bndbox.find('xmin').text)
                    ymin = float(bndbox.find('ymin').text)
                    xmax = float(bndbox.find('xmax').text)
                    ymax = float(bndbox.find('ymax').text)
                    
                    x_center = (xmin + xmax) / 2.0 / width
                    y_center = (ymin + ymax) / 2.0 / height
                    bbox_width = (xmax - xmin) / width
                    bbox_height = (ymax - ymin) / height
                    
                    class_id = class_mapping[class_name]
                    f.write(f"{class_id} {x_center} {y_center} {bbox_width} {bbox_height}\n")

# Example usage
convert_voc_to_yolo('../datasets/voc_annotations/train', '../datasets/labels/train')
convert_voc_to_yolo('../datasets/voc_annotations/val', '../datasets/labels/val')
```

这个脚本会将VOC格式的标注文件转换为YOLO格式的标注文件。确保你的VOC标注文件存储在`../datasets/voc_annotations/train`和`../datasets/voc_annotations/val`目录中。

### 总结
通过上述步骤，你可以成功地使用YOLOv8训练岩石分类检测数据集，并实现可视化评估。
