import os
os.environ["APP_ENV"] = "dev"

import gc
import sys
import shutil
import argparse
import subprocess
from pathlib import Path

from utils import paths

from warnings import simplefilter
simplefilter("ignore")

PIPELINE_STEPS = {
    0: {
        "name": "Fetch OHLCV Data",
        "module": "pipeline.fetch_ohlcv_data",
        "description": "Fetch Ticker's Open, High, Low, Close, and Volume (OHLCV) Historical Data using yfinance",
    },
    1: {
        "name": "Fetch Foreign Flow and Non Regular Data",
        "module": "pipeline.fetch_foreign_flow_non_regular_data",
        "description": "Fetch an additional historical data containing foreign flow and non-regular market from the IDX website",
    },
    2: {
        "name": "Select Ticker to Process",
        "module": "pipeline.select_ticker_to_process",
        "description": "Select a model-development universe using fundamental and OHLCV strength",
    },    
    3: {
        "name": "Prepare Technical Indicators",
        "module": "pipeline.prepare_technical_indicators",
        "description": "Generate technical indicators for all downloaded stock data",
    },
    4: {
        "name": "Generate Labels",
        "module": "pipeline.generate_labels",
        "description": "Generate target labels for all tickers with technical indicators",
    },
    5: {
        "name": "Train Model V1",
        "module": "pipeline.train_models",
        "description": "Develop the first version of the model",
    },
    6: {
        "name": "Train Model V2",
        "module": "pipeline.train_models",
        "description": "Develop the second version of the model",
    },
    7: {
        "name": "Train Model V3",
        "module": "pipeline.train_models",
        "description": "Develop the third version of the model",
    },
    8: {
        "name": "Forecast Stocks V1",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    9: {
        "name": "Forecast Stocks V2",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    10: {
        "name": "Forecast Stocks V3",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    11: {
        "name": "Combine Forecasts 5dd",
        "module": "pipeline.combine_forecasts",
        "description": "Combine forecast data from several model variations into a single file",
    },
    12: {
        "name": "Combine Forecasts 10dd",
        "module": "pipeline.combine_forecasts",
        "description": "Combine forecast data from several model variations into a single file",
    },
    13: {
        "name": "Train Model V4",
        "module": "pipeline.train_models",
        "description": "Develop the fourth version of the model",
    },
    14: {
        "name": "Forecast Stocks V4 5dd",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    15: {
        "name": "Forecast Stocks V4 10dd",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    }
}

def run_step(step_num, args):
    """Run a single pipeline step as a Python module"""
    step = PIPELINE_STEPS[step_num]

    print(f"\n{'=' * 80}")
    print(f"RUNNING STEP {step_num}: {step['name'].upper()}")
    print(f"{'=' * 80}\n")

    cmd = [sys.executable, "-m", step["module"]]

    if step['module'] in ["pipeline.fetch_foreign_flow_non_regular_data"] and args.with_docker:
        cmd.extend(["--with_docker"])

    if step_num == 0:
        cmd.extend(["--start_date", '2020-01-01'])

    elif step_num == 1:
        pass
    
    elif step_num == 2:
        pass

    elif step_num == 3:
        cmd.extend(["--process_selected_ticker"])

    elif step_num == 4:
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--target_column", 'Close'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])

    elif step_num == 5:
        cmd.extend(["--model_version", '1'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])

    elif step_num == 6:
        cmd.extend(["--model_version", '2'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
    
    elif step_num == 7:
        cmd.extend(["--model_version", '3'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--workers", "4"])
    
    elif step_num == 8:
        cmd.extend(["--model_version", '1'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--csv_folder_path", str(paths.get_label_dir())])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 9:
        cmd.extend(["--model_version", '2'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--csv_folder_path", str(paths.get_label_dir())])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 10:
        cmd.extend(["--model_version", '3'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--csv_folder_path", str(paths.get_label_dir())])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 11:
        cmd.extend(["--model_versions", '1,2,3'])
        cmd.extend(["--windows", '5'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])

    elif step_num == 12:
        cmd.extend(["--model_versions", '1,2,3'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
    
    elif step_num == 13:
        cmd.extend(["--model_version", '4'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain'])
    
    elif step_num == 14:
        cmd.extend(["--model_version", '4'])
        cmd.extend(["--windows", '5'])
        cmd.extend(["--label_types", 'median_gain'])
        cmd.extend(["--csv_folder_path", str(paths.get_combined_forecasts_window_dir(5))])
        cmd.extend(["--min_validation_gini", '0'])

    elif step_num == 15:
        cmd.extend(["--model_version", '4'])
        cmd.extend(["--windows", '10'])
        cmd.extend(["--label_types", 'median_gain'])
        cmd.extend(["--csv_folder_path", str(paths.get_combined_forecasts_window_dir(10))])
        cmd.extend(["--min_validation_gini", '0'])

    try:
        subprocess.run(cmd, check=True)
        print(f"\nStep {step_num} completed")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\nStep {step_num} failed with exit code {e.returncode}")
        return False

def main():
    parser = argparse.ArgumentParser(
        description="Run the ML-Stock-Analysis model development pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--with_docker",
        dest='with_docker', 
        action='store_true',
        help="A boolean for stating whether the system uses docker. If True, than the program wouldn't us multiprocessing"
    )
    parser.add_argument(
        "--start_step",
        dest="start_step",
        type=int,
        choices=sorted(PIPELINE_STEPS),
        default=min(PIPELINE_STEPS),
        help="Pipeline step to start from (default: %(default)s)",
    )
    parser.add_argument(
        "--end_step",
        dest="end_step",
        type=int,
        choices=sorted(PIPELINE_STEPS),
        default=max(PIPELINE_STEPS),
        help="Pipeline step to end at, inclusive (default: %(default)s)",
    )
    parser.add_argument(
        "--skip_prod_sync",
        dest="bypass_copy_from_prod",
        action="store_true",
        help="Keep the existing data/dev directory instead of recreating it from data/prod",
    )

    parser.set_defaults(with_docker=False)

    args = parser.parse_args()

    if args.end_step < args.start_step:
        parser.error("--end_step must be greater than or equal to --start_step")

    prod_dir = Path('data/prod')
    dev_dir = Path('data/dev')
    base_dir = Path('data/base')

    if args.bypass_copy_from_prod:
        print("\n" + "=" * 80)
        print("BYPASSING DEV DIRECTORY SYNC FROM PROD")
        print("=" * 80)
        print("Keeping the existing data/dev directory")
    else:
        print("\n" + "=" * 80)
        print("SYNCING DEV DIRECTORY FROM PROD")
        print("=" * 80)

        if dev_dir.exists():
            shutil.rmtree(dev_dir)

        if prod_dir.exists():
            shutil.copytree(prod_dir, dev_dir)
            print("Successfully copied data/prod to data/dev")
        else:
            shutil.copytree(base_dir, dev_dir)
            print("Warning: data/prod does not exist. copied data/base to data/dev")

    steps_to_run = [
        step_num
        for step_num in sorted(PIPELINE_STEPS)
        if args.start_step <= step_num <= args.end_step
    ]

    print("\n" + "=" * 80)
    print("ML-Stock-Analysis")
    print("=" * 80)
    print(f"Steps to run: {steps_to_run}")
    
    failed_steps = []
    for step_num in steps_to_run:
        success = run_step(step_num, args)

        if not success:
            failed_steps.append(step_num)
            print(f"\nStopping pipeline due to failure in step {step_num}")
            break
        
        gc.collect()

    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)

    if not failed_steps:
        print("All steps completed!")
        
        print("\n" + "=" * 80)
        print("PROMOTING DEV DIRECTORY TO PROD")
        print("=" * 80)
        
        if prod_dir.exists():
            shutil.rmtree(prod_dir)
            
        shutil.copytree(dev_dir, prod_dir)
        print("Successfully promoted data/dev to data/prod")
        
        return 0
    else:
        print(f"Pipeline failed at step {failed_steps[0]}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
