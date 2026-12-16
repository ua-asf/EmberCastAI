# EmberCast AI

EmberCastAI makes predictions about where wild fires are likely to burn within the next 24 hours.
It does so by analyzing radar images, elevation, fuels, previous fire growth, and a weather forecast. 
A convolutional U-net neural network translates all of this information into a fire probability for each pixel. 
The very same code generates datasets using fire perimeter data from NASA and trains the model. 
Everything operates in Docker and is open source.

**Web app:** <https://ua-asf.github.io/EmberCastAI/>

## What you need

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and a free
[NASA Earthdata account](https://urs.earthdata.nasa.gov/users/new). Before your first run, sign in to
[ASF Search](https://search.asf.alaska.edu) and download any one file so your account accepts the data
agreements. You will also need an email address for LANDFIRE's fuel service, which only uses it to
count users.

## Run the model

**1. Make a settings file.** In an empty folder, create a file called `.env` with these two lines:

```bash
EARTHDATA_TOKEN=eyJ0eXAi...     # from https://urs.earthdata.nasa.gov/user_tokens
LANDFIRE_EMAIL=you@example.com
```

The token is optional and expires after 60 days. Without one you type your Earthdata login into the
web app each time.

**2. Start the backend.**

```bash
mkdir -p tmp
docker run -d --name embercast -p 8000:8000 --env-file .env -v "$PWD/tmp:/app/tmp" \
  ghcr.io/ua-asf/embercastai:latest
curl http://localhost:8000/     # prints {"Hello":"World"} once it's up
```

This downloads the image with the trained model inside and starts it in the background. Downloaded data
is kept in the `tmp` folder so later predictions are faster. Run `docker logs -f embercast` to see what
it is doing. Stop it with `docker stop embercast` and start it again with `docker start embercast`.

**3. Find a fire that is burning now.** The model predicts from the present, so it needs a live fire.
NASA FEDS maps large fires in North America about every 12 hours. The first command lists recent fires
and the second prints one fire's outline:

```bash
docker exec embercast python3 gui_inputs.py --region north_america
docker exec embercast python3 gui_inputs.py --region north_america --fire <id>
```

You can also use `alaska`, `western_us`, `california`, `pacific_nw`, `great_basin` or `southwest` as
the region. Add `--days 10` to look further back, since there may be no fires in winter. Fires that are
5 to 20 km across with an outline less than 12 hours old work best.

**4. Run a prediction.** Open the [web app](https://ua-asf.github.io/EmberCastAI/) in Chrome, Edge or
Firefox. Safari blocks it. Enter your Earthdata login, paste the `POLYGON((...))` line and click
**Run Model**. If you set a token, anything typed in the login boxes works. You will see progress as
the backend downloads radar, elevation, fuels and weather. After a few minutes the predicted spread is
drawn over the terrain. The web page only talks to the backend on your own computer, so your login never
leaves your machine except to reach NASA.

If something fails, the error shows up in the app and in `docker logs embercast`. A radar error usually
means no satellite has passed over the fire recently, so try a different fire.

## Score a model

`evaluate.py` tests models on fires they never saw during training. It needs a training dataset, which
you can build with the steps in the next section.

```bash
docker compose run --rm api python3 evaluate.py checkpoints/best_model_24h.pth
```

You can list more than one model file to compare them on the same fires. The score to watch is
**`newF1`**, which measures how well the model finds newly burned ground on a scale from 0 to 1. The
`copyF1` score shows what you would get by simply copying today's outline. It is always high because
most of tomorrow's fire is already burning today, so it is only a baseline. Add `--split mixed` to test
on fires from every region. Only compare models on fires that none of them trained on.

On 95 Alaska fires held back from training, the released model scores a newF1 of 0.459. Its precision
is 0.864, its recall is 0.922 and its IoU is 0.805. Copying today's outline scores a newF1 of 0.

## Train your own

Clone the repository and run the pipeline. If it stops, running the same command again picks up where
it left off.

```bash
git clone https://github.com/ua-asf/EmberCastAI.git && cd EmberCastAI
cp .env.example .env          # add EARTHDATA_TOKEN and LANDFIRE_EMAIL
docker compose build          # takes 10-20 minutes the first time
docker compose run --rm pipeline --data-gb 15 --layers all
```

The pipeline collects pairs of fire outlines taken about a day apart from NASA FEDS. It downloads radar,
elevation, fuels and weather for each pair. Then it trains the model and saves the best one as
`checkpoints/best_model_24h.pth`, which is the file the backend serves.

The `--data-gb` option limits how much each run downloads, and `0` removes the limit. Use `--steps train`
to retrain on data you already have. On a Linux machine with an NVIDIA GPU, run
`docker compose --profile gpu run --rm pipeline-gpu` instead. Keep the `finalized_dataset` folder because
it holds your training data. The `tmp` folder is only a download cache and can be deleted. If training
stops without an error, give Docker more memory and add `--num-workers 0`.

| Option | What it does |
|---|---|
| `--layers all` | Uses every input, the same as the released model |
| `--val-region mixed` | Holds back 15% of fires from every region for scoring |
| `--epochs 60` | Sets the number of passes over the data and stops early after 12 with no improvement |
| `--fresh` | Starts over instead of continuing |

To serve your own model, run `docker compose up api` from the repository instead of `docker run`. You
can also run the web app locally with `docker compose --profile gui up gui` and open
<http://localhost:8080>.

## Settings

Put these in your `.env` file.

| Setting | What it does |
|---|---|
| `EARTHDATA_TOKEN` | Earthdata token, which replaces the login in the app |
| `EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD` | Used when there is no token. Put single quotes around a password that contains `$` |
| `LANDFIRE_EMAIL` | Any email address, used for LANDFIRE downloads |
| `EMBERCAST_DEVICE` | `auto`, `cpu`, `cuda` or `cuda:1` |
| `EMBERCAST_CHECKPOINT` | Serves a specific model file |
| `EMBERCAST_STRIDE` | Tile step for predictions. A bigger value is faster but rougher |

## Known limits

FEDS outlines come from 375 m satellite pixels every 12 hours so their edges are only accurate to a few
hundred meters. The weather comes from a single point for each fire which means the model misses winds shaped
by valleys and ridges (currently). Canada has no LANDFIRE data at all so its fuels come from ESA WorldCover land cover
instead. Each fire also needs a recent radar pass over its whole area, and can sometimes be missing in the
eastern US.

## Credits

- Fire outlines: NASA Fire Events Data Suite (FEDS) through NASA VEDA. Chen, Y. et al. 2022,
  *Scientific Data* 9, 249, <https://doi.org/10.1038/s41597-022-01343-0>
- Radar: JPL OPERA, distributed by the Alaska Satellite Facility
- Elevation: Copernicus DEM GLO-30, © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
  2014-2018, provided under COPERNICUS by the European Union and ESA
- Fuels: LANDFIRE from the USGS and US Forest Service, public domain
- Land cover: ESA WorldCover 2021, CC BY 4.0
- Weather: ERA5 from the Copernicus Climate Change Service and ECMWF open data

The EmberCast code is MIT licensed. Each data source keeps its own terms.
