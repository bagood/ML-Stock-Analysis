import os
os.environ["APP_ENV"] = "prod"

import sys
import argparse
import subprocess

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
        "name": "Prepare Technical Indicators",
        "module": "pipeline.prepare_technical_indicators",
        "description": "Generate technical indicators for all downloaded stock data",
    },
    3: {
        "name": "Generate Labels",
        "module": "pipeline.generate_labels",
        "description": "Generate target labels for all tickers with technical indicators",
    },
    4: {
        "name": "Forecast Stocks V1",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    5: {
        "name": "Forecast Stocks V2",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    6: {
        "name": "Forecast Stocks V3",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    7: {
        "name": "Combine Forecasts 5dd",
        "module": "pipeline.combine_forecasts",
        "description": "Combine forecast data from several model variations into a single file",
    },
    8: {
        "name": "Combine Forecasts 10dd",
        "module": "pipeline.combine_forecasts",
        "description": "Combine forecast data from several model variations into a single file",
    },
    9: {
        "name": "Forecast Stocks V4 5dd",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    10: {
        "name": "Forecast Stocks V4 10dd",
        "module": "pipeline.forecast_stocks",
        "description": "Generate stock forecasts using the trained models",
    },
    11: {
        "name": "Generate Scores",
        "module": "pipeline.generate_score",
        "description": "Generate composite score using score card models",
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
        cmd.extend(["--process_selected_ticker"])

    elif step_num == 1:
        cmd.extend(["--process_selected_ticker"])
    
    elif step_num == 2:
        pass

    elif step_num == 3:
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--target_column", 'Close'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--forecast_bool"])
    
    elif step_num == 4:
        cmd.extend(["--model_version", '1'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--csv_folder_path", str(paths.get_label_dir())])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 5:
        cmd.extend(["--model_version", '2'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--csv_folder_path", str(paths.get_label_dir())])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 6:
        cmd.extend(["--model_version", '3'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
        cmd.extend(["--csv_folder_path", str(paths.get_label_dir())])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 7:
        cmd.extend(["--model_versions", '1,2,3'])
        cmd.extend(["--windows", '5'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])

    elif step_num == 8:
        cmd.extend(["--model_versions", '1,2,3'])
        cmd.extend(["--windows", '5,10'])
        cmd.extend(["--label_types", 'median_gain,median_loss'])
    
    elif step_num == 9:
        cmd.extend(["--model_version", '4'])
        cmd.extend(["--windows", '5'])
        cmd.extend(["--label_types", 'median_gain'])
        cmd.extend(["--csv_folder_path", str(paths.get_combined_forecasts_window_dir(5))])
        cmd.extend(["--min_validation_gini", '0'])

    elif step_num == 10:
        cmd.extend(["--model_version", '4'])
        cmd.extend(["--windows", '10'])
        cmd.extend(["--label_types", 'median_gain'])
        cmd.extend(["--csv_folder_path", str(paths.get_combined_forecasts_window_dir(10))])
        cmd.extend(["--min_validation_gini", '0'])
    
    elif step_num == 11:
        cmd.extend(["--windows", '5,10'])

    try:
        subprocess.run(cmd, check=True)
        print(f"\nStep {step_num} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nStep {step_num} failed with exit code {e.returncode}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run the ML-Stock-Analysis daily forecasting pipeline",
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

    parser.set_defaults(with_docker=False)
    
    args = parser.parse_args()

    steps_to_run = [
        step_num
        for step_num in sorted(PIPELINE_STEPS)
        if step_num >= args.start_step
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

    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)

    if not failed_steps:
        print("All steps completed!")
        return 0
    else:
        print(f"Pipeline failed at step {failed_steps[0]}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
