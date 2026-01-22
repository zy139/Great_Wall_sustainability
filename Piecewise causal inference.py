import dowhy
from dowhy import CausalModel
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pyparsing

data_mpg = pd.read_csv('group3Scaled.csv')
indicator = ['PRE','TMPmean','TMPmax','TMPmin','WS','RH','DayLST','NightLST','HDEs',
             'HWEs','WWEs','HDWEs','GDP','POP','LCR','MRD','LS','Elev','Slp','PD','LSI',
             'FVC','LAI','AGB','NDVI','NPP','SOS','EOS','NM','HSA','NKPP','SCE']

# Data normalization
scaler = StandardScaler()
df_scaled = data_mpg.copy()
df_scaled[indicator] = scaler.fit_transform(data_mpg[indicator])
use_scaled = True
data_for_model = df_scaled if use_scaled else data_mpg

'''Causal inference '''
causal_graph = """
digraph {
MRD -> PEIT;
MRD -> AGB;
MRD -> HSA;
AGB -> PEIT;
HSA -> PEIT;
LAI -> AGB;
WWEs -> LAI;
WWEs -> AGB;
WWEs -> PEIT;
HDEs -> LAI;
HDEs -> AGB;
HDEs -> PEIT;
}
"""
model = CausalModel(
                    data = data_mpg,
                    treatment = ['HDEs'],
                    outcome = 'PEIT',
                    graph = causal_graph
)
model.view_model()  # View the directed acyclic graph (DAG)
identified_estimand = model.identify_effect()
estimate = model.estimate_effect(
    identified_estimand,
    method_name="backdoor.linear_regression",
    test_significance=True
)
random_common_cause_test = model.refute_estimate(identified_estimand, estimate, method_name="random_common_cause")
placebo_test = model.refute_estimate(identified_estimand, estimate, method_name="placebo_treatment_refuter", placebo_type="permute")
data_subset_refuter_test = model.refute_estimate(identified_estimand, estimate, method_name="data_subset_refuter")

print(estimate)
print(random_common_cause_test)
print(data_subset_refuter_test)
print(placebo_test)






