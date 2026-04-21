import pandas as pd
from utilsforecast.plotting import plot_series

Y_df = pd.read_parquet('https://m5-benchmarks.s3.amazonaws.com/data/train/target.parquet')
Y_df = Y_df.rename(columns={
    'item_id': 'unique_id', 
    'timestamp': 'ds', 
    'demand': 'y'
})
Y_df['ds'] = pd.to_datetime(Y_df['ds'])

cols = Y_df['unique_id'].str.split('_', expand=True)

# Crear columnas base
Y_df['category'] = cols[0]
Y_df['department'] = cols[1]
Y_df['item'] = Y_df['category'] + cols[2]
Y_df['state'] = cols[3]
Y_df['store'] = cols[4]

# Crear un DataFrame sample

#Y_small = Y_df[['state', 'store', 'item'] + ['ds', 'y']].copy()
Y_small = Y_df[['store', 'item'] + ['ds', 'y']].copy()

item_sales = (
    Y_small
    .groupby('item')['y']
    .sum()
)

#top_items = item_sales.nlargest(3).index
low_items = item_sales.nsmallest(5).index  

#selected_items = list(top_items) + list(low_items)
selected_items = list(low_items)

Y_small = Y_small[Y_small['item'].isin(selected_items)]

#cols = ['state', 'store', 'item']
cols = ['store', 'item']

Y_small = (
    Y_small
    .groupby(['ds'] + cols)['y']
    .sum()
    .reset_index()
)

Y_small['unique_id'] = (
    #Y_small['state'] + '_' +
    Y_small['store'] + '_' +
    Y_small['item'] 
)

print("nodos:", Y_small[cols].drop_duplicates().shape[0])

Y_small['unique_id'] = Y_small['unique_id'].astype(str)
Y_small = Y_small.reset_index(drop=True)
Y_small.to_excel('data_sample_M5.xlsx', index=False)

