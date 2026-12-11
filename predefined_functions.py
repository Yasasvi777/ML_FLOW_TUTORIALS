import numpy as np
import pandas as pd

def model_predict_prob(test_df, treatment_model,train_treated_df,test_treated_df, control_model,train_control_df,test_control_df, target_function):
    col = target_function[0]
    treatment_model.fit(train_treated_df.drop(columns = target_function),train_treated_df[col])
    control_model.fit(train_control_df.drop(columns = target_function),train_control_df[col])
    test_df["p_treatment"] = treatment_model.predict_proba(test_treated_df.drop(columns=target_function))[:, 1]
    test_df["p_control"] = control_model.predict_proba(test_control_df.drop(columns=target_function))[:, 1]
    test_df["uplift_score"] = test_df["p_treatment"] - test_df["p_control"]
    test_df["uplift_percentile"] = test_df["uplift_score"].rank(pct=True)

    test_df["uplift_segment"] = pd.cut(
        test_df["uplift_percentile"],
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=[
            "Bottom 20%",
            "20-40%",
            "40-60%",
            "60-80%",
            "Top 20%"
        ]
    )

    return test_df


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
