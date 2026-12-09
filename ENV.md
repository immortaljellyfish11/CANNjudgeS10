# CANNjudgeS10

## Environment

- Hardware: Atlas A2 / Ascend 910B
- CANN: Community Edition 9.1.0
- Operator language: Ascend C
- Compute unit: `ascend910b`

## Build

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cd <project>/code
bash build.sh -j4
```

## NPU Example

```bash
DEVICE_ID=0 bash build.sh -j4 -e
```

Each project keeps the CANNJudge template layout. Generated build directories and run packages stay outside version control.
