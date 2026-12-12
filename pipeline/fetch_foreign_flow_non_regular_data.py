import argparse
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

from utils import paths

from fetchForeignFlowAndNonRegularData.main import(
    fetch_foreign_flow_and_non_regular_ticker_data, 
    process_foreign_flow_and_non_regular_ticker_data
)
from fetchForeignFlowAndNonRegularData.helper import (
    _get_all_active_market_date, 
    _get_all_active_market_date_to_backfill
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline Description: Fetch an additional historical data containing foreign flow and non-regular market from the IDX website"
    )

    parser.add_argument(
        "--raw_csv_folder_path",
        type=str,
        default=str(paths.get_raw_foreign_flow_non_regular_dir()),
        help="Directory path where CSV files will be saved",
    )

    parser.add_argument(
        "--csv_folder_path",
        type=str,
        default=str(paths.get_foreign_flow_non_regular_dir()),
        help="Directory path where CSV files will be saved",
    )

    parser.add_argument(
        "--fetch_type",
        type=str,
        choices=["all", "backfill"],
        default='backfill',
        help="",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=cpu_count(),
        help="Number of parallel workers to use (default: CPU count)",
    )

    parser.add_argument(
        "--with_docker",
        dest='with_docker', 
        action='store_true',
        help="A boolean for stating whether the system uses docker. If True, than the program wouldn't us multiprocessing"
    )
    
    parser.add_argument(
        "--process_selected_ticker",
        dest='process_selected_ticker', 
        action='store_true',
        help="A boolean enusring that the tickers being processed are just the selected ones",
    )

    parser.set_defaults(with_docker=False)
    parser.set_defaults(process_selected_ticker=False)
    
    args = parser.parse_args()

    paths.get_raw_foreign_flow_non_regular_dir().mkdir(parents=True, exist_ok=True)
    paths.get_foreign_flow_non_regular_dir().mkdir(parents=True, exist_ok=True)

    if args.fetch_type == 'all':
        active_market_dates = _get_all_active_market_date()

    elif args.fetch_type == 'backfill':
        fetched_active_market_dates = _get_all_active_market_date()
        active_market_dates = _get_all_active_market_date_to_backfill(fetched_active_market_dates)

    print("=" * 80)
    print("PIPELINE DESCRIPTION: FETCH FOREIGN FLOW AND NON-REGULAR DATA")
    print("=" * 80)
    print()
    
    if len(active_market_dates) > 0:
        print(f"Starting fetch for {len(active_market_dates)} active market dates")

        results = fetch_foreign_flow_and_non_regular_ticker_data(active_market_dates, args.with_docker)

        print("\n" + "=" * 80)
        print("FETCH SUMMARY")
        print("=" * 80)
        
        success_count = 0
        failed_active_market_dates = []

        for active_market_date, success, message in results:
            if success:
                success_count += 1
            else:
                failed_active_market_dates.append((active_market_date, message))

        if failed_active_market_dates:
            print("Failed active market date fetch:")
            for active_market_date, message in failed_active_market_dates:
                print(f"{active_market_date}  - {message}")

        else:
            print("All active market dates fetched successfully!")

        print("=" * 80)
        print(f"Fetched: {success_count}/{len(active_market_dates)} weekday dates")
        print("=" * 80)
    
    else:
        print("=" * 80)
        print('All active market dates has been fetched')
        print("=" * 80)

    csv_files = paths.get_raw_foreign_flow_non_regular_dir().rglob('*.csv')
    combined_df = pd.concat((pd.read_csv(file) for file in csv_files), ignore_index=True)

    all_tickers = combined_df['Stock Code'].unique()

    if args.process_selected_ticker:
        selected_ticker_to_process_df = pd.read_csv(paths.get_selected_ticker_and_industry_list_path())
        selected_tickers = selected_ticker_to_process_df['Ticker'].values

        all_tickers = list(set(selected_tickers).intersection(set(all_tickers)))
        
    fetch_args = [
        (ticker, combined_df)
        for ticker in all_tickers
    ]

    with Pool(processes=args.workers) as pool:
        _ = list(
            tqdm(
                pool.imap(process_foreign_flow_and_non_regular_ticker_data, fetch_args),
                total=len(fetch_args),
                desc="Processing ticker's Foreign Flow and Non Regular data",
                unit="ticker",
            )
        )
    
    print("=" * 80)
    print('All foreign market data has been processed')
    print("=" * 80)