SHELL := /bin/bash

PY := python
CASE ?= case01
OUT  := data/$(CASE)

FEB      ?= data/p2.feb
MESH_FEB ?= data/p2_mesh.feb

VTK  ?= data/p2.43.vtk
P    ?= 10.0
UNIT ?= kPa

.PHONY: mkcase validate_loss clean

mkcase:
	mkdir -p "$(OUT)"
	$(PY) scripts/build_case_from_feb.py --feb "$(FEB)" --mesh-feb "$(MESH_FEB)" --out "$(OUT)"

validate_loss:
	$(PY) scripts/validate_loss_from_febio.py --case "$(OUT)" --vtk "$(VTK)" --p "$(P)" --p-unit "$(UNIT)" --debug

clean:
