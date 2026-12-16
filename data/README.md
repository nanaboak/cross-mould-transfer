# Data files

The data are not part of this repository. Put the twelve csv files in one folder and pass it with `--folder`.

| Mould | File name |
|---|---|
| A (source) | `MDK_TrainingData.csv`, `Viscosity_TrainingData.csv`, `Tensile_TrainingData.csv` |
| B | `Mold_B_MDK_TrainingData.csv`, `Mold_B_Viscosity_TrainingData.csv`, `Mold_B_Tensile_TrainingData.csv` |
| C | `Mold_C_..._TrainingData.csv` (same pattern) |
| D | `Mold_D_..._TrainingData.csv` (same pattern) |

`Mold B_...` with a space instead of the underscore is also accepted.

MDK is the gear diameter (measurement over pins), Viscosity the solution viscosity and Tensile the tensile force.

Each row is one moulded part. Columns used:

- `Value` – measured quality characteristic
- `CavityNumber` – cavity 1 to 4
- `ID_Zk` – shot (cycle) identifier, shared by the parts of one shot
- `DateTime_Zk` – time stamp of the shot
- `BatchNumberResin`, `OrderNumber` – resin lot and production order
- process values of the machine (`ActTim...`, `ActVol...`, `ActPrs...`, `ActTmp...`, `ActFlw...`); the full list is `RAW_PROCESS_FEATURES` and the cavity pressure columns in `p7_common.py`
