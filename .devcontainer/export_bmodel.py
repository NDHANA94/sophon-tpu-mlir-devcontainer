import argparse
import os
import yaml



def parse_yaml_config(config_file):
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

def is_quantize_valid(quantize, processor):
    if quantize == 'F32' and processor in ['BM1688', 'BM1684X', 'BM1684', 'CV186X', 'CV183X', 'CV182X', 'CV181X', 'CV180X', 'BM1690']:
        return True
    if quantize == 'F16' and processor in ['BM1688', 'BM1684X', 'CV186X', 'CV183X', 'CV182X', 'CV181X', 'CV180X', 'BM1690']:
        return True
    if quantize == 'BF16' and processor in ['BM1688', 'BM1684X', 'CV186X', 'BM1690']:
        return True
    if quantize == 'INT8' and processor in ['BM1688', 'BM1684X', 'BM1684', 'CV186X', 'CV183X', 'CV182X', 'CV181X', 'CV180X', 'BM1690']:
        return True
    if quantize == 'INT4' and processor in ['BM1688', 'CV186X', 'BM1690']:
        return True
    if quantize == 'F8E4M3' and processor in ['BM1690']:
        return True
    return False

def validate_config(config):
    # 1. validate model_name
    if config.get('model_name') is None:
        raise ValueError("Model name must be specified in the configuration file.")
    
    # 2. validate mlir_export configurations
    mlir_export_config = config.get('mlir_export', {})
    if not mlir_export_config:
        raise ValueError("MLIR export configuration must be specified in the configuration file.")
    # 2.1 validate model_def file
    if not mlir_export_config.get('model_def'):
        raise ValueError("Model definition path (model_def) must be specified in the mlir_export configuration.")
    if os.path.splitext(mlir_export_config['model_def'])[1] != '.onnx':
        raise ValueError("The model definition file must be in ONNX format (.onnx).")
    if os.path.exists(mlir_export_config['model_def']) is False:
        raise FileNotFoundError(f"The specified model definition file does not exist: {mlir_export_config['model_def']}")
    # 2.2 validate input_shape
    if not mlir_export_config.get('input_shape'):
        raise ValueError("Input shape (input_shape) must be specified in the mlir_export configuration.")
    
    # 3. validate bmodel_export configurations
    bmodel_export_config = config.get('bmodel_export', {})
    if not bmodel_export_config:
        raise ValueError("BModel export configuration must be specified in the configuration file.")
    # 3.1 validate quatize
    if 'quantize' not in bmodel_export_config:
        raise ValueError("Quantization option (quantize) must be specified in the bmodel_export configuration.")
    # 3.2 validate processor
    if not bmodel_export_config.get('processor'):
        raise ValueError("Processor type (processor) must be specified in the bmodel_export configuration.")
    # 3.3 validate processor type
    valid_processors = ['BM1688', 'BM1684X', 'BM1684', 'CV186X', 'CV183X', 'CV182X', 'CV181X', 'CV180X', 'BM1690']
    if bmodel_export_config['processor'] not in valid_processors:
        raise ValueError(f"Invalid processor type: {bmodel_export_config['processor']}. Valid options are: {valid_processors}")
    # 3.4 validate quantize and processor compatibility
    if not is_quantize_valid(bmodel_export_config['quantize'], bmodel_export_config['processor']):
        raise ValueError(f"Quantization type {bmodel_export_config['quantize']} is not supported on processor {bmodel_export_config['processor']}.")
    # 3.5 validate reqired params for INT8/F8E4M3 quantization
    if bmodel_export_config.get('quantize') == 'INT8' or bmodel_export_config.get('quantize') == 'F8E4M3':
        if not bmodel_export_config.get('calib_dataset'):
            raise ValueError("Calibration dataset (calib_dataset) must be specified in the bmodel_export configuration for INT8/F8E4M3 quantization.")
        if os.path.exists(bmodel_export_config['calib_dataset']) is False:
            raise FileNotFoundError(f"The specified calibration dataset path does not exist: {bmodel_export_config['calib_dataset']}")
        if not bmodel_export_config.get('calib_input_num'):
            raise ValueError("Number of calibration inputs (calib_input_num) must be specified in the bmodel_export configuration for INT8/INT4 quantization.")


def is_calib_needed(quantize):
    if quantize == 'INT8' or quantize == 'F8E4M3':
        return True
    return False

def get_mlir_export_args(model_name, mlir_export_config):
    # Extract and return MLIR export arguments from the configuration
    model_def = mlir_export_config.get('model_def')
    input_shape = mlir_export_config.get('input_shape')
    input_types = mlir_export_config.get('input_types')
    resize_dims = mlir_export_config.get('resize_dims')
    keep_aspect_ratio = mlir_export_config.get('keep_aspect_ratio')
    mean = mlir_export_config.get('mean')
    scale = mlir_export_config.get('scale')
    pixel_format = mlir_export_config.get('pixel_format')
    channel_format = mlir_export_config.get('channel_format')
    output_names = mlir_export_config.get('output_names')
    test_input = mlir_export_config.get('test_input')
    mlir = f"{model_name}.mlir"
    args = ""
    args += f" --model_name {model_name}"
    args += f" --model_def {model_def}"
    input_shape = f"[[{','.join([','.join(map(str, shape)) for shape in input_shape])}]]"
    args += f" --input_shape {input_shape}"
    if input_types: 
        args += f" --input_types {input_types}"
    if resize_dims: 
        args += f" --resize_dims {resize_dims}"
    if keep_aspect_ratio is True: 
        args += f" --keep_aspect_ratio"
    if mean: 
        mean = ','.join(map(str, mean))
        args += f" --mean {mean}"
    if scale: 
        scale = ','.join(map(str, scale))
        args += f" --scale {scale}"
    if pixel_format:
        args += f" --pixel_format {pixel_format}"
    if channel_format: 
        args += f" --channel_format {channel_format}"
    if output_names: 
        output_names = ','.join(map(str, output_names))
        args += f" --output_names {output_names}"
    if test_input: 
        args += f" --test_input {test_input}"
        test_result = f"{model_name}_top_outputs.npz"
        args += f" --test_result {test_result}"
    args += f" --mlir {mlir}"
    return args


def get_bmodel_export_args(model_name, bmodel_export_config):
    # Extract and return BModel export arguments from the configuration
    mlir = f"{model_name}.mlir"
    quantize = bmodel_export_config.get('quantize')
    processor = bmodel_export_config.get('processor')
    num_core = bmodel_export_config.get('num_core')
    calib_table = None
    tolerance = bmodel_export_config.get('tolerance')
    test_input = f"{model_name}_in_f32.npz"
    test_reference = f"{model_name}_top_outputs.npz"
    compare_all = bmodel_export_config.get('compare_all')
    skip_validation = bmodel_export_config.get('skip_validation')
    bmodel = f"{model_name}_{processor}_{quantize}_{num_core if num_core else 1}_core.bmodel"
    if is_calib_needed(quantize):
        calib_table = f"{model_name}_cali_table"
    args = ""
    args += f" --mlir {mlir}"
    args += f" --quantize {quantize}"
    args += f" --processor {processor}"
    if num_core:
        args += f" --num_core {num_core}"
    if calib_table:
        args += f" --calibration_table {calib_table}"
    if tolerance: 
        tolerance_str = ','.join(map(str, tolerance))
        args += f" --tolerance {tolerance_str}"
    args += f" --test_input {test_input}"
    args += f" --test_reference {test_reference}"
    if compare_all is True: 
        args += f" --compare_all"
    if skip_validation is True: 
        args += f" --skip_validation"
    args += f" --model {bmodel}"
    return args

def get_calibration_args(model_name, dataset, input_num):
    mlir = f"{model_name}.mlir"
    calib_table = f"{model_name}_cali_table"
    args = ""
    args += f" {mlir}"
    args += f" --dataset {dataset}"
    args += f" --input_num {input_num}"
    args += f" -o {calib_table}"
    return args


def export_onnx_to_mlir(model_name, mlir_export_config):
    mlir_args = get_mlir_export_args(model_name, mlir_export_config)
    print("\n\033[92m================== MODEL TRANSFORM ========================\033[0m")
    print(f"\033[94m>>> Executing: model_transform {mlir_args}\033[0m\n")
    os.system(f"model_transform {mlir_args}")
    print(f"\n\033[92m>>> MLIR model exported: {os.getcwd()}/{model_name}.mlir\033[0m\n")
    print("\033[92m----------------------------------------------------------------------\033[0m")
    

def export_mlir_to_bmodel(model_name, bmodel_export_config):
    bmodel_args = get_bmodel_export_args(model_name, bmodel_export_config)
    print("\n\033[92m================== MODEL DEPLOY ==========================\033[0m")
    print(f"\033[94m>>> Executing: model_deploy {bmodel_args}\n\033[0m")
    os.system(f"model_deploy {bmodel_args}")
    print(f"\n\033[92m>>> BModel exported: {os.getcwd()}/{model_name}_{bmodel_export_config.get('processor')}_{bmodel_export_config.get('quantize')}_{bmodel_export_config.get('num_core',1)}_core.bmodel\033[0m\n")
    print("\033[92m----------------------------------------------------------------------\033[0m")

def generate_calib_table(model_name, dataset, input_num):
    calib_args = get_calibration_args(model_name, dataset, input_num)
    print("\n\033[92m================== GENERATE CALIBRATION TABLE ===========\033[0m")
    print(f"\033[94m>>> Executing: run_calibration {calib_args}\n\033[0m")
    os.system(f"run_calibration {calib_args}")
    print(f"\n\033[92m>>> Calibration table generated: {os.getcwd()}/{model_name}.mlir\033[0m\n")
    print("\033[92m----------------------------------------------------------------------\033[0m")


def main():
    parser = argparse.ArgumentParser(description="Export model to BModel format.")
    parser.add_argument('--config', type=str, required=True, help='Path to the YAML configuration file.')
    args = parser.parse_args()

    config = parse_yaml_config(args.config)

    # parse and validate model name
    validate_config(config)
    model_name = config.get('model_name')
    mlir_export_config = config.get('mlir_export')
    bmodel_export_config = config.get('bmodel_export')

    # create a workspace directory for outputs
    if not os.path.exists(f"ws/{model_name}"):
        os.makedirs(f"ws/{model_name}")
    else :
        print(f"\033[93mWorkspace directory ws/{model_name} already exists. Files may be overwritten.\033[0m")
    os.chdir(f"ws/{model_name}")

    # export steps
    export_onnx_to_mlir(model_name, mlir_export_config)
    if is_calib_needed(bmodel_export_config.get('quantize')):
        calib_dataset = bmodel_export_config.get('calib_dataset')
        calib_input_num = bmodel_export_config.get('calib_input_num')
        generate_calib_table(model_name, calib_dataset, calib_input_num)
    export_mlir_to_bmodel(model_name, bmodel_export_config)

    
        

if __name__ == "__main__":
    main()