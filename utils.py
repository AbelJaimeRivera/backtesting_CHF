import pandas as pd
import numpy as np
import re
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, MinTrace

#### 1. LIMPIEZA Y FORMATEO
def tidy_intervals(df):
    id_vars =['unique_id', 'ds', 'intervalo', 'nivel']
    value_cols =[c for c in df.columns if '-lo-' in c or '-hi-' in c]
    
    df_long = df.melt(
        id_vars=id_vars,
        value_vars=value_cols,
        var_name='metric',
        value_name='value'
    )
    df_long = df_long.dropna(subset=['value'])
    
    def parse_metric(m):
        if '/' in m:
            pattern = r'(.+?)/(.*?)-(lo|hi)-([0-9\.]+)'
            match = re.match(pattern, m)
            if match:
                modelo, reconciler, bound, lvl = match.groups()
                return pd.Series([modelo, reconciler, bound, float(lvl)])
        else:
            pattern = r'(.+?)-(lo|hi)-([0-9\.]+)'
            match = re.match(pattern, m)
            if match:
                modelo, bound, lvl = match.groups()
                return pd.Series([modelo, 'base', bound, float(lvl)])
        return pd.Series([None]*4)
    
    df_long[['modelo', 'reconciler', 'bound', 'nivel_col']] = df_long['metric'].apply(parse_metric)
    return df_long[['unique_id', 'ds', 'metric', 'modelo', 'reconciler', 'intervalo', 'bound', 'nivel', 'value']]


def limpiar_puntos(df):
    df = df.copy()
    cols_validas =[c for c in df.columns if ('-lo-' not in c and '-hi-' not in c)]
    return df[cols_validas]

def deduplicar_puntos(df):
    df = df.copy()
    df = df.drop(columns=['intervalo', 'nivel'], errors='ignore')
    df = df.drop_duplicates(subset=['unique_id', 'ds'])
    return df

def preparar_puntos_para_metricas(df):
    df = limpiar_puntos(df)
    df = deduplicar_puntos(df)
    return df
  

def reconciliador(reconcilers, Y_hat_df, Y_fitted_df, S_df, tags, intervals_methods, levels):
    results_list =[]
    
    for intervals_method in intervals_methods:
        hrec = HierarchicalReconciliation(reconcilers=reconcilers)
        
        for level in levels:
            lvl = level[0]  
            
            Y_rec_df = hrec.reconcile(
                Y_hat_df=Y_hat_df, 
                Y_df=Y_fitted_df, 
                S_df=S_df, 
                tags=tags,
                intervals_method=intervals_method,
                level=level
            )

            Y_rec_df = Y_rec_df.copy()
            Y_rec_df["intervalo"] = intervals_method
            Y_rec_df["nivel"] = lvl
            results_list.append(Y_rec_df)
    
    results_df = pd.concat(results_list, ignore_index=True)
    puntos_df = preparar_puntos_para_metricas(results_df)
    intervalos_df = tidy_intervals(results_df)
    return puntos_df, intervalos_df


#### 2. METRICAS DE INTERVALOS (PROBABILÍSTICAS)
def preparar_intervalos(df_long, y_real_df):
    df_pivot = df_long.pivot_table(
        index=['unique_id', 'ds', 'intervalo', 'nivel', 'modelo', 'reconciler'],
        columns='bound',
        values='value'
    ).reset_index()
    
    df_pivot = df_pivot.merge(
        y_real_df[['unique_id', 'ds', 'y']],
        on=['unique_id', 'ds'],
        how='left'
    )
    return df_pivot

def quantile_score(y, q, p):
    return 2 * ((y < q) * (1 - p) * (q - y) + (y >= q) * p * (y - q))

def compute_quantile_scores(df):
    df = df.copy()
    nivel_norm = np.where(df['nivel'] > 1, df['nivel'] / 100.0, df['nivel'])
    df['alpha'] = 1 - nivel_norm
    df['p_low'] = df['alpha'] / 2
    df['p_high'] = 1 - df['alpha'] / 2
    df['qs_low'] = quantile_score(df['y'], df['lo'], df['p_low'])
    df['qs_high'] = quantile_score(df['y'], df['hi'], df['p_high'])
    return df

def winkler_score(y, lo, hi, alpha):
    width = hi - lo
    score = width.copy()
    below = y < lo
    above = y > hi
    score[below] += 2 * alpha * (lo[below] - y[below])
    score[above] += 2 * alpha * (y[above] - hi[above])
    return score

def compute_winkler(df):
    df = df.copy()
    nivel_norm = np.where(df['nivel'] > 1, df['nivel'] / 100.0, df['nivel'])
    df['alpha'] = 1 - nivel_norm
    df['winkler'] = winkler_score(df['y'], df['lo'], df['hi'], df['alpha'])
    return df

def compute_coverage(df):
    df = df.copy()
    df['covered'] = (df['y'] >= df['lo']) & (df['y'] <= df['hi'])
    coverage = (
        df.groupby(['unique_id', 'intervalo', 'nivel', 'modelo', 'reconciler'])['covered']
        .mean()
        .reset_index(name='coverage')
    )
    return coverage

def evaluar_intervalos(df_long, y_real_df):
    df = preparar_intervalos(df_long, y_real_df)
    df = compute_quantile_scores(df)
    df = compute_winkler(df)
    
    coverage = compute_coverage(df)
    
    resumen = (
        df.groupby(['unique_id', 'intervalo', 'nivel', 'modelo', 'reconciler'])
        .agg(
            winkler=('winkler', 'mean'),
            qs_low=('qs_low', 'mean'),
            qs_high=('qs_high', 'mean')
        )
        .reset_index()
        .merge(coverage, on=['unique_id', 'intervalo', 'nivel', 'modelo', 'reconciler'])
    )
    
    # CRPS: Promedio general de todos los QS para obtener una proxy de la integral
    df_qs = df.melt(
        id_vars=['unique_id', 'intervalo', 'modelo', 'reconciler'],
        value_vars=['qs_low', 'qs_high'],
        value_name='qs'
    )
    crps_df = df_qs.groupby(['unique_id', 'intervalo', 'modelo', 'reconciler'])['qs'].mean().reset_index()
    crps_df.rename(columns={'qs': 'crps'}, inplace=True)
    
    resumen = resumen.merge(crps_df, on=['unique_id', 'intervalo', 'modelo', 'reconciler'], how='left')
    return resumen


#### 3. METRICAS PUNTUALES
def wmape(y, yhat, eps=1e-8):
    denom = np.sum(np.abs(y))
    if denom < eps:
        return np.nan
    return np.sum(np.abs(y - yhat)) / denom

def rmse(y, yhat):
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    mask = ~np.isnan(y) & ~np.isnan(yhat)
    if mask.sum() == 0:
        return np.nan
    return np.sqrt(np.mean((y[mask] - yhat[mask])**2))

def bias(y, yhat):
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    mask = ~np.isnan(y) & ~np.isnan(yhat)
    if mask.sum() == 0:
        return np.nan
    return np.mean(yhat[mask] - y[mask])

def mase(y, yhat):
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    n = len(y)
    if n < 2:
        return np.nan
    scale = np.mean(np.abs(np.diff(y)))
    if scale == 0:
        return np.nan
    return np.mean(np.abs(y - yhat)) / scale

def evaluar_puntual(Y_hat_df, Y_fitted_df, Y_test_df, Y_train_df):
    
    def compute_metrics(df, tipo):
        df = df.copy()
        pred_cols =[c for c in df.columns if c not in ['unique_id', 'ds', 'y']]
        results = []
        for col in pred_cols:
            tmp = df[['unique_id', 'ds', 'y', col]].dropna()
            if tmp.empty:
                continue
            tmp = tmp.rename(columns={col: 'yhat'})
            
            agg = (
                tmp.groupby('unique_id')
                .apply(lambda g: pd.Series({
                    'wmape': wmape(g['y'], g['yhat']),
                    'rmse': rmse(g['y'], g['yhat']),
                    'bias': bias(g['y'], g['yhat']),
                    'mase': mase(g['y'], g['yhat'])
                }))
                .reset_index()
            )
            
            agg_long = agg.melt(
                id_vars=['unique_id'],
                value_vars=['wmape', 'rmse', 'bias', 'mase'],
                var_name='error_tipo',
                value_name='valor'
            )
            
            agg_long['modelo'] = col.split('/')[0]
            agg_long['reconciler'] = col.split('/')[1] if '/' in col else 'base'
            agg_long['tipo'] = tipo
            results.append(agg_long)
            
        if not results:
            return pd.DataFrame()
        return pd.concat(results, ignore_index=True)
    
    df_out = Y_hat_df.merge(Y_test_df[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'], how='left')
    out_metrics = compute_metrics(df_out, 'out_sample')
    
    df_in = Y_fitted_df.drop(columns=['y'], errors='ignore').merge(Y_train_df[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'], how='left')
    in_metrics = compute_metrics(df_in, 'in_sample')
    
    final = pd.concat([in_metrics, out_metrics], ignore_index=True)
    final = final.replace([np.inf, -np.inf], np.nan)
    return final


#### 4. PREPARACIÓN EXCEL OUT/IN
def preparar_outsample(Y_hat_df, Y_test_df):
    df_out = Y_hat_df.merge(Y_test_df[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'], how='left')
    cols = ['unique_id', 'ds', 'y'] +[c for c in df_out.columns if c not in ['unique_id', 'ds', 'y']]
    return df_out[cols]

def preparar_insample(Y_fitted_df, Y_train_df):
    df_in = Y_fitted_df.drop(columns=['y'], errors='ignore').merge(Y_train_df[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'], how='left')
    cols = ['unique_id', 'ds', 'y'] +[c for c in df_in.columns if c not in ['unique_id', 'ds', 'y'] and '-lo-' not in c and '-hi-' not in c]
    return df_in[cols]


#### 5. FUNCIÓN MAESTRA BACKTESTING (NUEVA)
def ejecutar_backtesting(Y_df, S_df, tags, fcst, horizons_list, reconcilers, intervals_methods, levels, path):
    """
    Realiza la prueba de múltiples horizontes h (ej: [1, 2, 3, 4, 5, 6]), evalúa e inyecta la columna 'horizonte' a todos los resultados.
    """
    all_out =[]
    all_in = []
    all_inter = []
    all_err_i =[]
    all_err_p = []
    
    # Nivel de input para StatsForecast (requiere flat)
    flat_levels =[l[0] for l in levels]

    for h in horizons_list:
        print(f"🚀 Iniciando Forecast & Reconciliación para Horizonte h = {h}...")
        
        # 1. División Train / Test estricta por 'h' pasos
        Y_test_df = Y_df.groupby('unique_id').tail(h)
        Y_train_df = Y_df.drop(Y_test_df.index)
        
        # 2. Generación de Pronósticos Base
        Y_hat_df = fcst.forecast(df=Y_train_df, h=h, fitted=True, level=flat_levels)
        Y_fitted_df = fcst.forecast_fitted_values()
        
        # 3. Reconciliación Jerárquica Múltiple
        puntos_df, intervalos_df = reconciliador(
            reconcilers=reconcilers, 
            Y_hat_df=Y_hat_df, 
            Y_fitted_df=Y_fitted_df, 
            S_df=S_df, 
            tags=tags,
            intervals_methods=intervals_methods,
            levels=levels
        )
        
        # 4. Cálculos y formateo
        df_out = preparar_outsample(puntos_df, Y_test_df)
        df_in = preparar_insample(Y_fitted_df, Y_train_df)
        df_inter_err = evaluar_intervalos(intervalos_df, Y_test_df)
        df_punt_err = evaluar_puntual(puntos_df, Y_fitted_df, Y_test_df, Y_train_df)
        
        # 5. Inyección del ID de horizonte (h) y reordenamiento de columnas
        df_out.insert(2, 'horizonte', h)
        df_in.insert(2, 'horizonte', h)
        intervalos_df.insert(2, 'horizonte', h)
        
        df_inter_err.insert(1, 'horizonte', h)
        df_punt_err.insert(1, 'horizonte', h)
        
        # Guardar en las listas
        all_out.append(df_out)
        all_in.append(df_in)
        all_inter.append(intervalos_df)
        all_err_i.append(df_inter_err)
        all_err_p.append(df_punt_err)
        
    # 6. Unificación
    print("📦 Consolidando datasets...")
    final_out = pd.concat(all_out, ignore_index=True)
    final_in = pd.concat(all_in, ignore_index=True)
    final_inter = pd.concat(all_inter, ignore_index=True)
    final_err_i = pd.concat(all_err_i, ignore_index=True)
    final_err_p = pd.concat(all_err_p, ignore_index=True)
    
    # 7. Exportación Maestra
    print(f"💾 Guardando resultados finales en Excel: {path}")
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        final_out.to_excel(writer, sheet_name='out_sample', index=False)
        final_in.to_excel(writer, sheet_name='in_sample', index=False)
        final_inter.to_excel(writer, sheet_name='intervalos_reconciliador', index=False)    
        final_err_i.to_excel(writer, sheet_name='errores_intervalo', index=False)
        final_err_p.to_excel(writer, sheet_name='errores_puntual', index=False)
        
    print("✅ Backtesting Finalizado exitosamente.")
    return final_out, final_in, final_inter, final_err_i, final_err_p