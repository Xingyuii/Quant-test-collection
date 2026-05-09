import pandas as pd
import numpy as np

path = '/Users/sarah/01_code/00_Python' # replace with your path

def calculate_time_diff(df):
    """
    Calculate the time difference between order_time and fill_time.
    """
    df['time_diff'] = df['fill_time'] - df['order_time']
    return df


def find_max_time_diff(df):
    """
    Find the maximum time difference and the corresponding order_time and fill_time.
    """
    max_diff_row = df[df['time_diff'] == df['time_diff'].max()]
    max_diff = max_diff_row['time_diff'].values[0]
    max_order_time = max_diff_row['order_time'].values[0]
    max_fill_time = max_diff_row['fill_time'].values[0]
    return max_diff, max_order_time, max_fill_time


def compute_round_trips(trades):
    """
    Compute round trip trades with pnl and holding time.
    A round trip is when you completely enter and exit a position.
    """
    position = 0
    entry_buffer = []  # store tuples (time, price, direction)
    round_trips = []
    current_round_trip = None

    for _, row in trades.iterrows():
        dir_sign = 1 if row['direction'] == 'buy' else -1
        size = int(row['size'])
        price = float(row['fill_price'])
        time = int(row['fill_time'])

        # If in same direction, extend position
        if position == 0 or position * dir_sign > 0:
            # Starting or extending position
            if position == 0:
                # Start new round trip
                current_round_trip = {
                    'entry_time': time,
                    'entry_price': price,
                    'entry_size': size,
                    'direction': 'long' if dir_sign == 1 else 'short',
                    'exit_times': [],
                    'exit_prices': [],
                    'exit_sizes': []
                }
            
            entry_buffer.extend([(time, price, dir_sign)] * size)
            position += dir_sign * size
            
        else:
            # Closing or reducing position
            remaining_size = size
            while remaining_size > 0 and entry_buffer:
                etime, eprice, esign = entry_buffer.pop(0)
                
                # Add exit details to current round trip
                current_round_trip['exit_times'].append(time)
                current_round_trip['exit_prices'].append(price)
                current_round_trip['exit_sizes'].append(1)
                
                remaining_size -= 1
                position += dir_sign * 1
                
                # Check if position is completely closed
                if position == 0:
                    # Complete round trip - calculate metrics
                    entry_price = current_round_trip['entry_price']
                    exit_price = np.average(current_round_trip['exit_prices'], 
                                          weights=current_round_trip['exit_sizes'])
                    
                    # Calculate PnL (for short: profit when price goes down)
                    if current_round_trip['direction'] == 'short':
                        pnl = (entry_price - exit_price) * current_round_trip['entry_size']
                    else:  # long
                        pnl = (exit_price - entry_price) * current_round_trip['entry_size']
                    
                    # Calculate holding time in mins
                    holding = (time - current_round_trip['entry_time']) / (1000 * 60)
                    
                    round_trips.append({
                        "pnl": pnl, 
                        "holding": holding,
                        "direction": current_round_trip['direction'],
                        "size": current_round_trip['entry_size']
                    })
                    
                    current_round_trip = None

    return pd.DataFrame(round_trips)


def aggregate_metrics(rt_df):
    """
    Aggregate metrics of round - trip trades.
    """
    mean_pnl = rt_df['pnl'].mean()
    mean_holding = rt_df['holding'].mean()
    return mean_pnl, mean_holding


def main():
    # Load the data
    df = pd.read_csv(path+'/trades.csv')

    # Calculate time difference
    df = calculate_time_diff(df)

    # Find the maximum time difference
    max_diff, max_order_time, max_fill_time = find_max_time_diff(df)
    print(f"The maximum difference between order time and fill time is {max_diff} ms, with order time {max_order_time} ms and fill time {max_fill_time} ms.")

    # Compute round - trip trades
    rt_df = compute_round_trips(df)
    
    # Show the round trips for debugging
    print(f"\nIdentified {len(rt_df)} round trips:")
    if len(rt_df) > 0:
        print(rt_df[['pnl', 'holding', 'direction', 'size']].to_string(index=False))

    # Aggregate metrics
    mean_pnl, mean_holding = aggregate_metrics(rt_df)

    results = {
        "max_latency": {
            "max_diff": max_diff,
            "max_order_time": max_order_time,
            "max_fill_time": max_fill_time
        },
        "mean_pnl": mean_pnl,
        "mean_holding_minutes": mean_holding
    }
    return results


if __name__ == "__main__":
    final_results = main()
    print(final_results)
