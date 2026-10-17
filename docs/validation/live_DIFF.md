# Live reconstruction differences

Changed rows: 168

| Column | Changed rows | Maximum absolute difference |
|---|---:|---:|
| bhp_return_1m | 138 | 6.167190753003302e-07 |
| iron_assumed_available_at | 1 | n/a |
| iron_return_1m | 3 | 0.0 |
| iron_return_3m | 4 | 0.0 |
| next_month_return | 144 | 8.03086220191318e-07 |
| peer_miner_return_1m | 162 | 4.4353973870092656e-07 |
| rio_return_1m | 158 | 5.257070410935594e-07 |
| vale_return_1m | 145 | 8.03086220191318e-07 |
| vale_return_3m | 140 | 5.975739877997488e-07 |
| vale_volatility_21d | 166 | 1.437773818960264e-07 |

## Table 3 with current inputs

       period block  model  n      mae     rmse     r2_os  baseline_mae  baseline_rmse  macro_f1      cw_t  cw_p_one_sided  predicted_down  predicted_sideways  predicted_up  cw_p_holm  descriptive_criterion_met
   2026_check     P Forest  8 0.063008 0.071972 -0.326811      0.052063       0.062483  0.256410 -0.759469        0.763816               0                   8             0        NaN                      False
   2026_check     P  Ridge  8 0.051334 0.063208 -0.023337      0.052063       0.062483  0.256410 -1.196445        0.864765               0                   8             0        NaN                      False
   2026_check    PF Forest  8 0.063290 0.074602 -0.425546      0.052063       0.062483  0.256410 -3.856003        0.996878               0                   8             0        NaN                      False
   2026_check    PF  Ridge  8 0.056474 0.067378 -0.162837      0.052063       0.062483  0.256410 -3.305405        0.993488               0                   8             0        NaN                      False
retrospective     P Forest 82 0.066993 0.093200 -0.220268      0.065460       0.084370  0.266667 -0.419715        0.662098               1                  81             0        1.0                      False
retrospective     P  Ridge 82 0.065738 0.085186 -0.019446      0.065460       0.084370  0.264706 -1.931857        0.971563               0                  82             0        1.0                      False
retrospective    PF Forest 82 0.067743 0.089923 -0.135981      0.065460       0.084370  0.264706 -1.104933        0.863770               0                  82             0        1.0                      False
retrospective    PF  Ridge 82 0.071005 0.092900 -0.212440      0.065460       0.084370  0.291498 -0.329673        0.628751               0                  76             6        1.0                      False
