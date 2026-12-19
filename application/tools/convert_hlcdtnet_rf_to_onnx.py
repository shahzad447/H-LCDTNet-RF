import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np, tensorflow as tf, keras
from keras import layers, ops
src=open('./run/nb_exp2c.py').read()
exec(src[src.index("@keras.saving.register_keras_serializable(package='hlcdtnet')\nclass CBAM"):src.index("MAPS = [")])
m=keras.models.load_model('./run/results_exp2c/weights/H-LCDTNet-B_final_full.keras',compile=False,safe_mode=False)
print([i.shape for i in m.inputs], m.output.shape)
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
s1=tf.TensorSpec((None,224,224,3),tf.float32,name='image'); s2=tf.TensorSpec((None,156),tf.float32,name='color_texture')
f=tf.function(lambda x,c: tf.identity(m([x,c],training=False),name='probs')).get_concrete_function(s1,s2)
fr=convert_variables_to_constants_v2(f)
import tf2onnx
mp,_=tf2onnx.convert.from_graph_def(fr.graph.as_graph_def(),input_names=[t.name for t in fr.inputs],output_names=[fr.outputs[0].name],opset=17,output_path='hlcdtnet_b.onnx')
import onnxruntime as ort
V=np.load('./run/cache_v2/views_uint8.npy',mmap_mode='r'); HF=np.nan_to_num(np.load('./run/cache_v2/handcrafted.npy').astype('float32'))
x=np.asarray(V[:16,0],'float32'); c=HF[:16]
s=ort.InferenceSession('hlcdtnet_b.onnx'); print([(i.name,i.shape) for i in s.get_inputs()],[o.name for o in s.get_outputs()])
po=s.run(None,{s.get_inputs()[0].name:x, s.get_inputs()[1].name:c})[0]; pk=np.asarray(m([x,c],training=False))
print('max diff', np.abs(po-pk).max(), os.path.getsize('hlcdtnet_b.onnx')/1e6,'MB')
