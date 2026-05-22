import re
import csv
import argparse
from collections import defaultdict
from pathlib import Path

def parse_log_file(log_file_path):
    """Parse the log file and extract miner data."""
    miners = defaultdict(lambda: {
        'scores': [],
        'norms': [],
        'rmses': [],
        'ssims': [],
        'psnr_dbs': [],
        'reasons': [],
        'statuses': []
    })

    with open(log_file_path, 'r') as f:
        for line in f:
            # Skip empty lines and info/error lines
            line = line.strip()
            if not line or '|' in line or 'INFO' in line or 'ERROR' in line:
                continue

            # Parse key=value pairs from the line
            data = {}
            # Split by space and extract key=value
            parts = line.split()
            for part in parts:
                if '=' in part:
                    key, value = part.split('=', 1)
                    data[key] = value

            # Skip lines that don't have the expected metrics
            if 'uid' not in data or 'score' not in data:
                continue

            uid = data['uid']

            # Extract metrics with safe conversion
            try:
                score = float(data.get('score', 0))
                norm = float(data.get('norm', 0))
                rmse = float(data.get('rmse', 0))
                ssim = float(data.get('ssim', 0))
                psnr_db = float(data.get('psnr_db', 0))
                reason = data.get('reason', 'unknown')
                status = data.get('status', 'unknown')

                miners[uid]['scores'].append(score)
                miners[uid]['norms'].append(norm)
                miners[uid]['rmses'].append(rmse)
                miners[uid]['ssims'].append(ssim)
                miners[uid]['psnr_dbs'].append(psnr_db)
                miners[uid]['reasons'].append(reason)
                miners[uid]['statuses'].append(status)
            except (ValueError, KeyError):
                continue

    return miners

def calculate_statistics(miners):
    """Calculate statistics for each miner."""
    results = []

    for uid, data in sorted(miners.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0):
        if not data['scores']:
            continue

        # Calculate averages
        avg_score = sum(data['scores']) / len(data['scores'])
        avg_norm = sum(data['norms']) / len(data['norms'])
        avg_rmse = sum(data['rmses']) / len(data['rmses'])
        avg_ssim = sum(data['ssims']) / len(data['ssims'])
        avg_psnr_db = sum(data['psnr_dbs']) / len(data['psnr_dbs'])

        # Calculate min/max for each metric
        min_score = min(data['scores'])
        max_score = max(data['scores'])
        min_norm = min(data['norms'])
        max_norm = max(data['norms'])
        min_rmse = min(data['rmses'])
        max_rmse = max(data['rmses'])
        min_ssim = min(data['ssims'])
        max_ssim = max(data['ssims'])
        min_psnr_db = min(data['psnr_dbs'])
        max_psnr_db = max(data['psnr_dbs'])

        # Calculate success rate
        success_count = sum(1 for reason in data['reasons'] if reason == 'success')
        success_rate = success_count / len(data['reasons']) if data['reasons'] else 0

        # Get most common status
        from collections import Counter
        status_counter = Counter(data['statuses'])
        most_common_status = status_counter.most_common(1)[0][0] if status_counter else 'unknown'

        results.append({
            'uid': uid,
            'avg_score': avg_score,
            'min_score': min_score,
            'max_score': max_score,
            'avg_norm': avg_norm,
            'min_norm': min_norm,
            'max_norm': max_norm,
            'avg_rmse': avg_rmse,
            'min_rmse': min_rmse,
            'max_rmse': max_rmse,
            'avg_ssim': avg_ssim,
            'min_ssim': min_ssim,
            'max_ssim': max_ssim,
            'avg_psnr_db': avg_psnr_db,
            'min_psnr_db': min_psnr_db,
            'max_psnr_db': max_psnr_db,
            'success_rate': success_rate,
            'success_count': success_count,
            'total_count': len(data['reasons']),
            'most_common_status': most_common_status
        })

    return results

def save_to_csv(results, output_file):
    """Save results to CSV file."""
    if not results:
        print("No data to save!")
        return

    fieldnames = [
        'uid',
        'avg_score',
        'min_score',
        'max_score',
        'avg_norm',
        'min_norm',
        'max_norm',
        'avg_rmse',
        'min_rmse',
        'max_rmse',
        'avg_ssim',
        'min_ssim',
        'max_ssim',
        'avg_psnr_db',
        'min_psnr_db',
        'max_psnr_db',
        'success_rate',
        'success_count',
        'total_count',
        'most_common_status'
    ]

    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Results saved to {output_file}")
    print(f"Total miners analyzed: {len(results)}")

def get_min_max_values(results):
    """Calculate and return min/max values for all metrics."""
    if not results:
        return None

    metrics = {
        'avg_score': [r['avg_score'] for r in results],
        'avg_norm': [r['avg_norm'] for r in results],
        'avg_rmse': [r['avg_rmse'] for r in results],
        'avg_ssim': [r['avg_ssim'] for r in results],
        'avg_psnr_db': [r['avg_psnr_db'] for r in results],
        'success_rate': [r['success_rate'] for r in results]
    }

    min_max_stats = {}
    for metric_name, values in metrics.items():
        min_val = min(values)
        max_val = max(values)
        avg_val = sum(values) / len(values)

        # Find which miner has min/max value
        min_uid = next(r['uid'] for r in results if r[metric_name] == min_val)
        max_uid = next(r['uid'] for r in results if r[metric_name] == max_val)

        min_max_stats[metric_name] = {
            'min': min_val,
            'max': max_val,
            'avg': avg_val,
            'min_uid': min_uid,
            'max_uid': max_uid
        }

    return min_max_stats

def print_min_max_summary(min_max_stats):
    """Print min/max values summary in a formatted table."""
    if not min_max_stats:
        print("No statistics available!")
        return

    print("\n" + "="*80)
    print("MIN/MAX VALUES SUMMARY")
    print("="*80)
    print(f"{'Metric':<15} {'Min Value':<15} {'Min UID':<10} {'Max Value':<15} {'Max UID':<10}")
    print("-"*80)

    for metric_name, stats in min_max_stats.items():
        print(f"{metric_name:<15} {stats['min']:<15.6f} {stats['min_uid']:<10} "
              f"{stats['max']:<15.6f} {stats['max_uid']:<10}")

    print("\n" + "="*80)
    print("AVERAGES")
    print("="*80)
    print(f"{'Metric':<15} {'Average Value':<15}")
    print("-"*80)

    for metric_name, stats in min_max_stats.items():
        print(f"{metric_name:<15} {stats['avg']:<15.6f}")
    print("="*80)

def main():
    parser = argparse.ArgumentParser(
        description='Analyze miners log file and generate statistics report'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='Path to the input log file'
    )
    parser.add_argument(
        '--output',
        default='miner_statistics.csv',
        help='Path to the output CSV file'
    )

    args = parser.parse_args()
    log_file = args.input
    output_file = args.output

    # Verify input file exists
    if not Path(log_file).exists():
        print(f"Error: Input file '{log_file}' not found!")
        return

    print(f"Parsing log file: {log_file}")
    miners = parse_log_file(log_file)

    print(f"Found {len(miners)} miners")
    print("Calculating statistics...")
    results = calculate_statistics(miners)

    print("Saving to CSV...")
    save_to_csv(results, output_file)

    # Print min/max summary
    if results:
        min_max_stats = get_min_max_values(results)
        print_min_max_summary(min_max_stats)

if __name__ == '__main__':
    main()
