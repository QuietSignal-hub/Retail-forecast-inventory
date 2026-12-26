# Harbor & Main — Executive memo

**To:** VP of Supply Chain · **From:** Jayesh, Supply Chain Analytics · **Date:** December 25, 2026  
**Subject:** Forecasting and inventory policy — higher service, less working capital

## Bottom line

- **Service and working capital can both improve.** Replacing the 4-weeks-of-cover rule with a forecast-driven safety-stock policy lifts fill rate from 95.3% to 98.8% (target 97%) on about the same inventory, and cuts total inventory cost 36%.
- **Or release cash instead:** holding today's 95.3% fill needs $694K of inventory instead of $1.21M, freeing **$520K (43%)**. The 97% target is reachable on $814K.
- **Peak capacity is the next constraint.** The plan exceeds DC capacity in 39 DC-weeks; pre-build and temporary labour cover it for about $16K a year, but the Midwest DC (Wisconsin) runs at 99% utilisation and needs a structural decision.

## Today vs. proposed (evaluation year, day-by-day simulation)

| | Today | Proposed |
|---|---|---|
| Fill rate | 95.3% | 98.8% |
| Average inventory (at cost) | $1.21M | $1.23M |
| Days of supply | 15.5 | 15.0 |
| Total inventory cost / yr (holding + ordering + lost margin) | $2.12M | $1.36M |
| Forecast error (WAPE, weekly item x DC) | 25.1% | 21.8% |

## Findings

1. **Today's rule causes the paradox.** One rule for every item (4 weeks of cover on recent sales) ignores lead time and variability. Short-lead-time Foods carries 18 days of supply, while long-lead-time Hobbies runs at 86.8% fill. Because the rule reorders from sales, every stockout lowers the next order; fixing only that (planning on cleaned demand) already lifts fill to 97.9%.
2. **Stockouts are hiding demand.** Zero-sales runs too long to be ordinary demand point to lost sales of about 4.2% of units sold (2.8–5.6% under alternative detection rules). Without correcting for them, 20% of item-DCs would be planned as more volatile than they are, and carry excess safety stock.
3. **A better forecast is available, and simple where it should be.** Choosing a method per segment (a machine-learning model for most items; moving average or exponential smoothing where they are as good) cuts weekly forecast error from 25.1% to 21.8% WAPE (13% lower), tested on a year the methods never saw. Stable A items (34% of item-DCs, 70% of demand value) improve most: 21.0% to 18.1%.
4. **Service targets follow from costs.** A lost sale costs its margin (30–42% of price, category averages); holding a unit for a week costs about 0.5% of its cost. The cost-optimal targets are therefore high for every class: A 99.5%, B 99%, C 99% cycle service. Inventory moves from A items to the under-stocked tail.

## Decisions requested

1. **Adopt the forecast method by segment** and the weekly order-up-to policy with forecast-error safety stock (targets A 99.5%, B/C 99%).
2. **Pick the working-capital point:** hold today's service and release $520K, or keep today's inventory and reach 98.7% fill. Recommended: hit the 97% target on $814K and release $400K.
3. **Approve the peak plan** (pre-build within storage limits, temporary labour; about $16K/yr) and **open a capacity review for the Midwest DC (Wisconsin)**.
4. **Pilot first:** run the new policy on two departments for one quarter, tracking fill rate, days of supply and forecast bias weekly before rolling out.

![Efficient frontier](images/efficient_frontier.png)

_Demand is real (9,147 item × DC series of Walmart M5 unit sales, weeks Jan 2011–May 2016), presented as Harbor & Main. Unit costs, lead times, holding and order costs, DC capacity and today's rule are synthetic assumptions; every recommendation held in all sensitivity cases, but dollar values should be re-run on actual cost data before budgeting. Results are measured on the final 52 weeks, which no model, service target or allocation was fitted on._

Full analysis: [README](../README.md) · [methodology](methodology.md) · [S&OP decision summary](sop_decision_summary.md) · [assumptions](assumptions.md)
