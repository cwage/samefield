# Working on SameField

SameField helps an astrophotographer answer a practical question. When two
versions of the same field look different, what changed, and how can someone
else check?

**Measure objectively wherever possible. Make subjective decisions explicitly.
Preserve the evidence that informed both.**

## Where the project stands

The first tools grew out of comparing narrowband integrations of the Rosette
Nebula. More exposure time, different calibration frames and different color
choices can all change how the result looks. A smoother background can come
with wider stars. The photographer gets to decide if that trade is worth it.

The supported starting point is the two-image comparison in the
[README](README.md). The other modules are working extracts from experiments.
The [module guide](docs/modules.md) describes what each one does and which
assumptions remain. Their Python APIs can still change. The synthetic example exercises
the comparison without private data or a running image processor.

## How to work here

* Start with one question. Identify the fixed inputs, the change under test and
  the evidence that could distinguish the outcomes.
* Preserve inputs. Write new results to a fresh location. Use the same field,
  orientation, brightness convention, stretch and crop on both sides. State
  any rescaling, masks and cuts explicitly.
* Measure linear data before stretching. Label display-only measurements and
  keep them separate. Report failed checks and ambiguous outcomes. Leave
  aesthetic choices to the person reviewing the evidence.
* Keep measurements callable from Python with arrays and explicit arguments.
  Leave capture control, application launchers, connectors, machine paths,
  session manifests and personal choices with the caller. This repository
  must work offline once its dependencies are installed.
* Prefer a deterministic synthetic regression test with a known answer. Never
  bundle a user's captures, headers, logs or local setup. Check redistribution
  rights and attribution before including new code or example data.
* Run the local checks in the [README](README.md#development) after changes.
  Keep the dependency lock in sync with packaging changes.

## How this might grow

Start with a real comparison that someone wants to repeat. If several fields
need the same analysis, make its assumptions configurable, document the
units and failure modes, and promote it to a stable command. Useful directions
include testing a flat across a meridian flip, comparing frame cuts at matched
brightness, checking faint detail in two independent stacks and sharing
interactive before-and-after views.

New file readers and examples are welcome when they make a comparison easier
to reproduce. Keep a simple path through the toolkit for a user with two
exported images. A private processing pipeline can depend on this package and
supply its own selection rules, input locations and review decisions.
