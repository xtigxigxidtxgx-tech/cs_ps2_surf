# ==============================================================================
# CS 1.6 Surf Base - Pure PS2SDK Makefile (USB / uLaunchELF ready)
# Compila con ps2dev/ps2dev:latest -> genera cs16_surf.elf
# ==============================================================================

EE_BIN   = cs16_surf.elf
EE_OBJS  = src/main.o
EE_INCS  = -Isrc

EE_CFLAGS  += -O2 -Wall -Wno-unused-function -ffast-math -fno-strict-aliasing
EE_LDFLAGS +=
EE_LIBS    += -ldraw -lgraph -ldma -lpacket -lmath3d -lpad -lpatches -lm -lc -lkernel

.PHONY: all clean run reset

all: $(EE_BIN)
	@echo "=========================================="
	@echo " OK! Listo para USB uLaunchELF: $(EE_BIN)"
	@echo "=========================================="

clean:
	rm -f $(EE_BIN) $(EE_OBJS)

run: $(EE_BIN)
	ps2client execee host:$(EE_BIN)

reset:
	ps2client reset

include $(PS2SDK)/samples/Makefile.pref
include $(PS2SDK)/samples/Makefile.eeglobal
