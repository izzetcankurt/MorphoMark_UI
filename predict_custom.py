import argparse
import os
import torch
import model.model as module_arch
from parse_config import ConfigParser
from utils3d import Utils3D
from utils3d import Render3D
from prediction import Predict2D

class CustomDeepMVLM:
    def __init__(self, config, checkpoint_path):
        self.config = config
        self.logger = config.get_logger('predict')
        self.checkpoint_path = checkpoint_path
        self.device, self.model = self._load_model()

    def _prepare_device(self, n_gpu_use):
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            self.logger.warning("Warning: There's no GPU available on this machine,"
                                "prediction will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            self.logger.warning("Warning: The number of GPU's configured to use is {}, but only {} are available "
                                "on this machine.".format(n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
        return device

    def _load_model(self):
        print('Initialising model')
        model = self.config.initialize('arch', module_arch)

        print('Loading checkpoint from', self.checkpoint_path)
        device = self._prepare_device(self.config['n_gpu'])
        
        # weights_only=False required because the checkpoint pickles ConfigParser object
        checkpoint = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
            
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        
        return device, model

    def predict_one_file(self, file_name):
        render_3d = Render3D(self.config)
        image_stack, transform_stack = render_3d.render_3d_file(file_name)

        predict_2d = Predict2D(self.config, self.model, self.device)
        heatmap_maxima = predict_2d.predict_heatmaps_from_images(image_stack)

        u3d = Utils3D(self.config)
        u3d.heatmap_maxima = heatmap_maxima
        u3d.transformations_3d = transform_stack
        u3d.compute_lines_from_heatmap_maxima()
        u3d.compute_all_landmarks_from_view_lines()
        u3d.project_landmarks_to_surface(file_name)

        return u3d.landmarks

    @staticmethod
    def write_landmarks_as_vtk_points(landmarks, file_name):
        Utils3D.write_landmarks_as_vtk_points_external(landmarks, file_name)

    @staticmethod
    def write_landmarks_as_text(landmarks, file_name):
        Utils3D.write_landmarks_as_text_external(landmarks, file_name)

    @staticmethod
    def visualise_mesh_and_landmarks(mesh_name, landmarks=None):
        Render3D.visualise_mesh_and_landmarks(mesh_name, landmarks)

def main(config, model_path, input_file):
    print(f"Processing {input_file} with model {model_path}")
    
    # Instantiate custom predictor
    dm = CustomDeepMVLM(config, model_path)
    
    # Predict
    landmarks = dm.predict_one_file(input_file)
    
    # Save outputs
    base_name = os.path.splitext(input_file)[0]
    name_lm_vtk = base_name + '_predicted_landmarks.vtk'
    name_lm_txt = base_name + '_predicted_landmarks.txt'
    
    dm.write_landmarks_as_vtk_points(landmarks, name_lm_vtk)
    dm.write_landmarks_as_text(landmarks, name_lm_txt)
    
    print(f"Saved landmarks to {name_lm_txt} and {name_lm_vtk}")
    
    # Visualize (might fail if no display, but try)
    try:
        # dm.visualise_mesh_and_landmarks(input_file, landmarks)
        pass # Skip viz to avoid segfaults in headless env, user can check txt
    except Exception as e:
        print(f"Visualization failed: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Deep-MVLM Custom Predict')
    parser.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    parser.add_argument('-m', '--model', required=True, type=str,
                      help='path to checkpoint file')
    parser.add_argument('-i', '--input', required=True, type=str,
                      help='path to input 3D mesh file (.ply)')
    parser.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')

    args = parser.parse_args()
    
    # Extract arguments needed for main()
    model_path = args.model
    input_path = args.input

    # Pass the parser itself to ConfigParser so it can process standard args (-c, -r, etc)
    # Note: ConfigParser will call parse_args() again, which is harmless here.
    global_config = ConfigParser(parser)
    main(global_config, model_path, input_path)