import numpy as np

def cal_qini_coeff(df):
    df = df.sort_values('uplift_score',ascending=False)
    df['rank'] = df['uplift_score'].rank(ascending=False)
    df['population_fraction'] = df['rank']/len(df)
    df['treatment_cnt'] = df['treatment'].cumsum()
    df['control_cnt'] = (1 - df['treatment']).cumsum()
    df['treatment_conversion'] = (df['treatment']*df['conversion']).cumsum()
    df['control_conversion'] =  ((1-df['treatment'])*df['conversion']).cumsum()
    df['incremental_conversions'] = df['treatment_conversion'] - ((df['control_conversion']*df['treatment_cnt'])/df['control_cnt'].replace(0, np.nan))
    df['incremental_conversions'] = df['incremental_conversions'].fillna(0)
    qini_coefficient = np.trapezoid(df["incremental_conversions"],df["population_fraction"])
    return qini_coefficient

