# Check 1: Common start date
Need to find a common start date for all assets
Why? Rolling window correlation estimates needs a balanced matrix; same period obersvation for every asset
How? Drop every row where any ticker is missing. Take the first surviving date.

# Check 2: Staleness
Check if any price series is thin (low volume) or is not actually trading
Why? An asset that barely trades has a price that doesnt move -> Zero returns would cause a low measured corr with other actively traded assets-> could affect the network connectivity even if the true network connectivity (as measured by corr) is strong
How? Over the first 252 balanced days, compute each ticker's fraction of exactly zero return days and its median vol. Flag anything above 5% zero-return days. 
5% here is arbitarily chosen but with good logic. Assume in the default case where an exchange is open for trading 5 days a week. then nonactive trading days will be 2/7 ~ 28% of trading days.
Factor in exchange holidays and the percentage of non trading days would be (an estimate) 22% (also note we are using daily price series here). Using 5% as a threshold for zero-return days is a safe threshold for filtering stale assets.

# Check 3: Validation pair (VNQ/IYR)
Why? Does the pipeline correctly identify two assets that are nearly the same thing?
How? Unit test with VNQ and IYR as both are US REIT funds. Compute the corr of their daily return series (0.9910). also compute each others nearest neighbour under the distance metric d = sqrt(s(1-p)).
Both should return each other as their nearest neighbour as I didnt include any other funds with this similarity in exposures.

# Check 4: Dividend adjustment
Why? Need to check if the adjusted price series actually contain distributions. or is it price only? equity etfs pay dividends, bond etfs pay interest and commodity and future based indexes sometimes redistribute capital gains. All three depress the price on the ex-date and all three need readjusting.
We need to use and validate adj returns for the return series else the return series would be systematically distorted, corrupting its correlation with other assets
How? 
Part A (Reconciliation): On each ex-dividend date, verify
adjClose(t)/adjClose(t-1) ~= (close(t) * splitFactor(t) + divCash(t))/close(t-1)
Adjusted returns should equal to raw returns + dividend, also neeed to account for the split factor should there be any stock splits; if no splits on the ex-div date, splitFactor = 1

Part B (Magnitude):  
convert the price return vs total return gap into an implied annual yield and compare against known yields. rank by yields not pure pct point gap.
ann_yield = (1+total)/(1+price)^(1/years)-1

note abt bond indexes: Bonds return coupons not price appreciation. HYG's price return is negative while its total return is positive.



