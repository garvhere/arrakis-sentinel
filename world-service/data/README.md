# data/

`power_thar.csv` is not committed yet: the build machine had no access to the NASA POWER API.
Run `make fetch-power` once on a machine with internet access, then commit the CSV.

- Source: NASA POWER (Prediction Of Worldwide Energy Resources), daily point API, community RE,
  point near Jaisalmer (26.92 N, 70.90 E), year 2023, parameters T2M_MAX, T2M_MIN, RH2M, WS2M.
- Licence: NASA POWER data are publicly available; NASA asks for acknowledgement of the POWER
  project as the data source. Check https://power.larc.nasa.gov for the current terms before committing.
- Use: sets climate parameters only (diurnal temperature range, mean humidity and humidity range).
  Worms are fictional, so no real data labels anything. The app never calls the network at run time.

Until the file exists, `config/params.yaml` -> `climate:` holds Thar-like defaults, and the app labels
the climate source as "defaults (Thar-like, not yet fetched)".
