import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
src=open('./run/nb_multiclass_v3.py').read()
import numpy as np, tensorflow as tf, keras
from keras import layers, ops
exec(src[src.index("@keras.saving.register_keras_serializable(package='hlcdtnet')\nclass CBAM"):src.index("def build_head(")])
exec(src[src.index("@keras.saving.register_keras_serializable(package='hlcdtnet')\nclass ChainProbs"):src.index("def full_model(heads):")])
m=keras.models.load_model('./run/results_multiclass_v3/weights/H-LCDTNet_final_full.keras',compile=False)
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
spec=tf.TensorSpec((None,224,224,3),tf.float32,name='image')
f=tf.function(lambda x: tf.identity(m(x,training=False),name='probs')).get_concrete_function(spec)
fr=convert_variables_to_constants_v2(f)
import tf2onnx
gd=fr.graph.as_graph_def()
mp,_=tf2onnx.convert.from_graph_def(gd,input_names=[fr.inputs[0].name],output_names=[fr.outputs[0].name],opset=17,output_path='./lc/hlcdtnet_lc.onnx')
V=np.load('./run/cache_v2/views_uint8.npy',mmap_mode='r')
x=np.asarray(V[:16,0],'float32')
import onnxruntime as ort
s=ort.InferenceSession('./lc/hlcdtnet_lc.onnx'); print([i.name for i in s.get_inputs()],[o.name for o in s.get_outputs()])
po=s.run(None,{s.get_inputs()[0].name:x})[0]; pk=np.asarray(m(x,training=False))
print('max diff', np.abs(po-pk).max()); print(os.path.getsize('./lc/hlcdtnet_lc.onnx')/1e6,'MB')
