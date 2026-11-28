# EDA summary

Clean single-family sales analysed: **135,079** (county-wide median **$500,000**)

## Cleaning funnel

| step               | rule                                                                            |   rows_removed |   rows_remaining |
|:-------------------|:--------------------------------------------------------------------------------|---------------:|-----------------:|
| staging            | typed, de-duplicated (latest sale per parcel)                                   |              0 |           141348 |
| missing_core       | sale price, sale date, living space or location missing                         |            785 |           140563 |
| non_market_nominal | nominal-consideration transfer (price < $50k: quitclaims, $10 deeds)            |            224 |           140339 |
| non_market_vs_fcv  | price < 40% of Assessor full cash value (likely related-party/partial-interest) |            447 |           139892 |
| bulk_or_portfolio  | price > 3x Assessor value (likely multi-parcel/portfolio deed)                  |           1860 |           138032 |
| implausible_size   | living space outside 400-10,000 sq ft                                           |            105 |           137927 |
| pps_outlier        | price/sq ft outside 1st-99th percentile for its city                            |           2797 |           135130 |
| small_city         | city with fewer than 30 clean sales                                             |             51 |           135079 |

## Median price by city (300+ sales)

| city            |     n | median_price   | median_pps   |
|:----------------|------:|:---------------|:-------------|
| Paradise Valley |   672 | $4,200,000     | $863         |
| Scottsdale      |  9313 | $1,200,000     | $462         |
| Cave Creek      |  1305 | $920,000       | $360         |
| Rio Verde       |   480 | $915,000       | $402         |
| Fountain Hills  |   976 | $870,000       | $372         |
| Queen Creek     |  4648 | $674,995       | $260         |
| New River       |   381 | $645,000       | $286         |
| Gilbert         |  7820 | $605,000       | $283         |
| Chandler        |  6236 | $560,000       | $296         |
| Peoria          |  7807 | $555,000       | $264         |
| Wittmann        |   396 | $540,000       | $263         |
| Tempe           |  2219 | $535,000       | $307         |
| Litchfield Park |  2223 | $535,000       | $232         |
| Sun Lakes       |   970 | $505,000       | $267         |
| Mesa            | 13378 | $499,000       | $267         |
| Laveen          |  2212 | $489,000       | $231         |
| Waddell         |  1422 | $475,000       | $237         |
| Goodyear        |  6267 | $475,000       | $232         |
| Phoenix         | 28795 | $469,000       | $280         |
| Glendale        |  6626 | $445,000       | $248         |
| Surprise        | 11838 | $440,000       | $230         |
| Avondale        |  2951 | $430,000       | $228         |
| Tonopah         |   333 | $430,000       | $228         |
| Tolleson        |  1689 | $416,305       | $232         |
| Buckeye         |  8345 | $407,990       | $224         |
| Wickenburg      |   396 | $396,490       | $256         |
| Sun City West   |  2029 | $392,000       | $229         |
| El Mirage       |   735 | $355,000       | $231         |
| Sun City        |  1998 | $320,000       | $209         |

## Highest $/sq ft Assessor books (30+ sales)

|   book | primary_city    |    n | median_pps   |
|-------:|:----------------|-----:|:-------------|
|    169 | Paradise Valley |  210 | $900         |
|    172 | Scottsdale      |   86 | $801         |
|    168 | Paradise Valley |  234 | $687         |
|    171 | Phoenix         |  177 | $581         |
|    174 | Scottsdale      |  486 | $558         |
|    175 | Scottsdale      |  695 | $553         |
|    170 | Phoenix         |  193 | $545         |
|    128 | Phoenix         |  175 | $521         |
|    177 | Scottsdale      |   98 | $494         |
|    217 | Scottsdale      | 3131 | $483         |

## Spearman correlation with log(sale price)

|                |    rho |
|:---------------|-------:|
| living_space   |  0.779 |
| land_size      |  0.49  |
| price_per_sqft |  0.489 |
| longitude      |  0.361 |
| const_year     |  0.18  |
| latitude       |  0.038 |
| sale_year      | -0.009 |