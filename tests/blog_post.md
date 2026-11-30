# How to evaluate a rain forecast properly when no one really knows how much it rains?

**TL;DR:**
In science, benchmarks often only approximate reality because no ground truth exists. Rain forecast is a good example: no one knows exactly how much it rained at every point on Earth. On top of that, evaluating a rain forecast means scoring the amount of rain, its probability and its structure which is hard to capture with one metric. We built an open-source package that evaluates rain forecasts against several references (observations and satellite-based estimates) and with several metrics. It's meant as a starting point for the open-source community, so any contribution, especially from weather and climate scientists, is welcome!

## Why precipitation is hard to predict and evaluate

Forecasting precipitation accurately is important to predict floods, droughts and water supply, which have a direct impact on people’s lives, agriculture, natural disasters management, etc. But precipitation is harder to predict and evaluate than other variables such as temperature. Why is it harder?


<details>

<summary>Precipitation is very skewed</summary>
  Most of the time, it doesn’t rain, and heavy rain events are rare. Because of this, a model that predicts a little drizzle everywhere is right at most grid points and gets a decent RMSE score while missing the heavy events, which is what is most important for many applications. 

</details>

<details>
  
<summary>The exact location of the rain is hard to predict</summary>
A patch of rain is often only a few kilometers wide. Its exact position is hard to predict because it depends on small-scale processes, like where warm, moist air starts rising, that models don’t fully resolve and where small errors grow quickly. If a model predicts the right storm but 20 km off, it gets penalized twice: once for missing the rain where it fell, and once for predicting rain where it didn’t. This is called the double penalty. Because of it, a model trained to minimize RMSE learns to blur the rain, in a similar way that computer vision models trained with MSE produce blurry images.

</details>

<details>
  
<summary>We don't know exactly how much it rains</summary>
To evaluate a prediction, it needs to be compared with a ground truth. As we do not record rain at every point of the planet, there is no perfect ground truth, only references, which have their own errors. Observations (such as rain gauges) are accurate, but sparse and only measure a single point. Radars have a better spatial coverage but are not accurate in mountains and heavy storms. Reanalyses (such as ERA5 or CERRA) and satellite-based estimates (such as IMERG or PARDIG) are global, but they estimate the rain from a physics model or from satellite measurements, and therefore have their own biases. Yet many ML weather benchmarks, such as [Brightband](https://www.brightband.com/benchmarks) evaluate rain against ERA5, which is known to be inaccurate for rain. 

</details>

You can visualize how different rain maps disagree here on our [demo space](https://huggingface.co/spaces/EmmaScharfmann/visualizing-different-rain-maps)
![IMERG vs PARDIG](https://cdn-uploads.huggingface.co/production/uploads/6a2f0f8a8aec62a63aae7447/gq8Cej177HVZbY2CU2CxF.gif)


## How to evaluate precipitation predictions

To evaluate precipitation forecasts, we built [precipitation-benchmark](https://github.com/EmmaScharfmann/precipitation-benchmark). The goal is to put together reusable code to evaluate any weather forecast model (physics- or AI-based) against different rain maps, with different metrics.

**Set up:**
```bash
git clone https://github.com/EmmaScharfmann/precipitation-benchmark.git
cd precipitation-benchmark
uv sync
```

Everything is set in a config file (region, period, models, rain maps...). Then, this command downloads the data, run the evaluation and plots the figures:

```bash
uv run python scripts/evaluate.py --config configs/france.yaml
```

The forecasts come from [dynamical](dynamical.org), which publishes forecasts from many weather centres in the same format. Here, we compared four ensemble forecasts:

| Model|Type| From|
|---|---|---|
| IFS ENS|physics-based	|ECMWF|
|GEFS|	physics-based|NOAA|
|AIFS ENS|AI|	ECMWF|
|WeatherNext 2|AI|Google DeepMind|

An ensemble gives several possible forecasts (members) to describe the uncertainty. We used 10 members for each model. We evaluated them over France for a year, from July 2025 to Juny 2026, on the rain fallen in 6-hour windows, at a resolution of 0.25° (about 28 km), for forecasts from 6 hours to 10 days ahead.

### RMSE against one rain map: PARDIG

We started with what most benchmarks do: compute the RMSE of the forecasts against one rain dataset. For an ensemble, the RMSE is computed on the average of its members. Here, we use PARDIG, a recent satellite-based rain dataset from Google DeepMind. To compare PARDIG with the forecasts, we aggregate it to the same resolution (space resolution from 0.1° to 0.25° and time resolution from 15 minutes to 6 hours).

![RMSE against PARDIG](https://cdn-uploads.huggingface.co/production/uploads/6a2f0f8a8aec62a63aae7447/xheV5-eKKrFhDDQOHZKV7.png)

The two AI models, AIFS ENS and WeatherNext 2, have the lowest RMSE at every lead time. The RMSE of IFS ENS is about 0.05 mm higher than the two AI models (1 to 5%).

We compared all models against PARDIG but, as stated above, there is no ground truth for rain, and any rain map, including PARDIG, has its own biases. What does a difference of 0.05 mm mean when PARDIG itself is not perfect?

### RMSE against multiple rain maps: PARDIG and IMERG (statellite based), and gauge (observations)

To try to answer this question, we compare the forecasts against two other references: IMERG, also satellite-based, and Météo-France rain gauges (1,600 over France), which measure the rain at single points. Each gauge is compared with the forecast of the 0.25° cell it falls in, so a point against a 28 km average.

![RMSE against PARDIG, IMERG, Gauge](https://cdn-uploads.huggingface.co/production/uploads/6a2f0f8a8aec62a63aae7447/Ik_KaFspQCPXLOz7KjcRm.png)

While the ranking of the forecasts is the same against all three references, we can see that the size of the error changes more between reference than between models. It's about 0.3 mm higher against IMERG and the gauges than against PARDIG, while the models differ from each other by about 0.05 mm. In other words, choosing the rain dataset changes the error 5 to 10 times more than choosing the model. 

So, which model is the best? It depends what the best means. AIFS ENS and WeatherNext 2 have a better RMSE, meaning that they are better at being close to the average amount of rain. But what does that say about whether the precipitation is predicted at the right location or with the right probability? Not much. 

### Which other metrics are relevant (and often more relevant than an RMSE)

As we discussed above, evaluating precipitation is tricky. One way to evaluate a precipitation forecast is to calculate its RMSE against one or several datasets, as we did above. But RMSE rewards forecasts that spread a little rain everywhere. So how can we do better?

There is no single answer, because different metrics measure different things: whether the rain falls at the right place, whether its probability is right, whether heavy rain is caught... Depending on the use case, some of these matter more than others. Below, we summarize a few metrics and their trade-offs. This list is not exhaustive, but it covers the main aspects we wanted to compare the models on.

| Metric | What it evaluates | Interpretation | Pros | Cons |
|---|---|---|---|---|
| RMSE (Root Mean Square Error) | Amount of rain | Average error of the ensemble mean, with more weight on large errors | Easy to interpret | Rewards blurry forecasts |
| CRPS (Continuous Ranked Probability Score) | Amount and uncertainty | How close the ensemble is to what happened, and whether its spread covers it | Penalizes both overconfident and too vague ensembles | Computed point by point,  rewards blurry forecasts |
| Brier score| Probability of rain | Compares the probability of rain above a threshold with whether it actually rained | Can be used for rain and heavy rain | Relies on a threshold |
| SEDI | Detection of heavy rain | Share of heavy rain detected, against false alarms| Keeps its meaning however rare the event | Rewards predicting rain too often, relies on a threshold |
| Frequency bias | How often a amount of rain is predicted | Predicted heavy rain ÷ observed heavy rain  | Shows if a model can produce heavy rain at all | Relies on a threshold |

### How  do the models perform on these metrics? 

The heatmaps below compare each model with IFS ENS, which we use here as a baseline. Green means better than IFS ENS, red worse, grey cells mean that the difference is not significant. The number gives the size of the difference (in % for errors for CRPS, RMSE, Brier, and as a difference for the other scores).  

![Score card against IFS ENS](https://cdn-uploads.huggingface.co/production/uploads/6a2f0f8a8aec62a63aae7447/drBaePTLk-EOp3P3KTU51.png)

**Predicting how much rain and whether it will rain:** The two AI models are better at predicting the amount and the probability of rain than IFS ENS. AIFS ENS and WeatherNext 2 both have a better RMSE and CRPS, AIFS ENS also gives better probabilities of rain, especially in the first days. WeatherNext 2 also puts the rain in the right places best, as its SEDI for rain above 1 mm is better than IFS ENS's at almost every lead time, against all three datasets. GEFS, the other physics-based model, is worse than IFS ENS on almost all of these scores, especially against the gauges.

**Predicting heavy rain:** Both AI models predict rain above 20 mm in 6 hours less often than IFS ENS, which already predicts it less often than observed. Against the satellite datasets, they still catch heavy rain about as well as IFS ENS, and WeatherNext 2 sometimes better. But against the gauges, AIFS ENS misses more heavy rain than IFS ENS in the first week, and WeatherNext 2 at days 1 and 4. GEFS does the opposite: it predicts heavy rain more often, closer to what is observed, but often in the wrong places, so it catches less of it. In winter, the contrast gets stronger. Between December 2025 and February 2026, the AI models' advantage on the amount of rain holds against the satellite datasets, but mostly disappears against the gauges, and WeatherNext 2's probabilities of rain become worse than IFS ENS's in the first days against PARDIG. So depending on the season and on the rain data, the same models can look better or worse than IFS ENS.

**So, which model is better?** It depends even more on what you look at. Against satellite estimates, the AI models look better than IFS ENS on most scores, and as good for heavy rain. Against rain gauges, their advantage on the amount of rain mostly disappears, and they miss more heavy rain in the first days. Using only one rain dataset and one metric, we would have missed all these nuances. 

## Conclusions, limits and references

**So, how do you evaluate a rain forecast properly?** Choose different metrics and compare your model's performances against multiple datasets including observations, any time it is possible. Don't try to answer the question "is my model the best" but "at which task is my model the best".

**Limitations:**
- All analysis were made on only two regions (France and US) on one year only (July 2025 to June 2026).
- We considered only 10 members per ensemble, which may slightly change the results.
- We compared all models at the same resolution: 0.25° (about 28 km) and 6-hour windows. That's the native resolution of the AI models, but it wipes out what IFS ENS can do at finer resolution (about 9 km, every 3 hours).
- The winter covers only about 3 months, so its confidence intervals are wider

**References:**
- Forecasts: [dynamical.org](https://dynamical.org) (IFS ENS, AIFS ENS, GEFS, WeatherNext 2)
- Rain data: [PARDIG (Google DeepMind)](https://developers.google.com/weathernext/guides/pardig), [IMERG (NASA)](https://gpm.nasa.gov/data/imerg), [Météo-France](https://meteofrance.com/) hourly rain gauges
- Metrics: [CRPS, Hersbach (2000)](https://journals.ametsoc.org/view/journals/wefo/15/5/1520-0434_2000_015_0559_dotcrp_2_0_co_2.xml), [Brier score, Brier (1950)](https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2), [SEDI, Ferro and Stephenson (2011) ](https://doi.org/10.1175/WAF-D-10-05030.1).

**Feel free to contribute** This blog post and github repo is a starting point. Other regions, models, rain datasets or observation and metrics are all welcome, especially from people who work with rain data!