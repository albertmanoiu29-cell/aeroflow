# Changelog

All notable changes to AeroFlow Studio. Versions follow [semantic versioning](https://semver.org/);
download releases from the [Releases page](https://github.com/albertmanoiu29-cell/aeroflow/releases).

## [2.6.4] - 2026-12-13

### Added
- **Centre of pressure from OpenFOAM forces:** after an OpenFOAM run at an angle of attack, the CP at the top of the wind tunnel is located from the computed normal force and pitching moment, which covers pods, thick fins and separation that the shape estimate can't. It replaces the Barrowman estimate and shows a ± from how much the forces still moved; the tooltip shows the shape estimate for comparison.
  - The normal force includes the drag component, CN = CL cos α + CD sin α. For rockets this differs from lift by about the drag coefficient.
  - An OpenFOAM polar uses the slope dCm/dCN over the attached points (|α| ≤ 8°): this is the stability CP, and it cancels any moment the body has at 0°.
  - A single run needs |α| ≥ 0.5°; at 0° the shape estimate stays.
- **File ▸ Open OpenFOAM results…:** shows the flow of any finished OpenFOAM case folder, including ones AeroFlow did not set up, with the usual streamlines, slices and surface pressure.
  - The case is turned so the air runs along +X (the freestream comes from `0/U`). The body is every boundary that doesn't touch the outer box.
  - Drag and lift come from the case's `forces` output, averaged over the last 30 % of the run.
  - Opened cases are not added to the Instant-vs-OpenFOAM calibration.

## [2.6.3] - 2026-12-11

### Added
- **Centre of pressure**, in cm behind the nose, at the top of the wind tunnel for rockets, missiles, fuselages and drones. It is computed from the shape, so it works at 0° angle of attack:
  - Barrowman's method: the body terms, plus the fins' root and tip chords, sweep and span measured from the model, with body interference.
  - Slender-body theory for other shapes.
  - Matches hand Barrowman calculations within 0.1 cm.
  - Wings and closed bodies without fins show "—", because the method doesn't apply or there is no CP.

## [2.6.2] - 2026-12-09

### Fixed
- **Internal flow stuck in "snappyHexMesh: Refinement phase":** the external-flow refinement box was still active and refined the entire inside of the part (8× the cells per level, e.g. 107 000 → 773 000 cells for the venturi). It is off for internal flow: the venturi now meshes in about 30 s and a whole internal run (mesh, solve, results) takes about 3-4 minutes.
- **OpenFOAM lift and drag were the last iteration only:** on parts with an unsteady wake (pods, fin roots, blunt tails) the steady solution keeps swinging, so a symmetric body at 0° could show, for example, −1.2 N of lift. The coefficients are now averaged over the last 30 % of the run, and a warning gives their spread (e.g. CL +0.010 ± 0.045) when they have not settled.
- **No progress while meshing or solving:** the Flow type card and the status bar now show every stage, each refinement / snapping / layer iteration with the cell count, and the solver iterations, with a progress bar.
- **External OpenFOAM accuracy and run time:**
  - The wall function is now Spalding's law, which is valid at any y+. Snappy's layers put the wall cells at y+ ≈ 5-30, in the buffer layer, where the old k-based wall function is least accurate.
  - The run starts from a potential-flow solution (potentialFoam), not from a uniform flow.
  - A steady run stops on its own once CD and CL have settled over three 50-iteration windows. An oscillating wake never stops early: it runs to the end and gets the unsteady warning.
  - Prism layers now extrude around sharp edges, where a quarter of the wall faces used to get none.

### Added
- **Model viewer:**
  - The model is drawn in a light satin finish with crisp shading on sharp edges; the dark metallic look is gone.
  - Display modes: shaded, shaded + edges, wireframe and X-ray.
  - An orthographic projection.
  - A dimensions box giving the length, width and height in your units.
  - An open-edge check that shows mesh holes in red with a count.
  - Camera views frame the model more tightly.

## [2.6.1] - 2026-12-04

### Fixed
- **Turbocharger (and any small internal part) stuck in "snappyHexMesh: Refinement phase":** internal flow used the external-flow wall refinement (3-4 levels), which made ~0.2 mm cells on every wall of a 10 cm compressor. Internal parts now refine 1-2 levels (the base cell already resolves the inlet), only edges sharper than 60° count as features, and the mesh is capped at 3 million cells: the compressor meshes in minutes.
- **Pumps, compressors and fans did not conserve mass** (several times more water left than entered): the rotating-wall condition was applied to the whole housing, which then pushed fluid through its own walls. Only the impeller's walls inside the rotating zone turn now; the housing is a stationary, non-rotating patch. Stationary walls that border rotating cells also leak in OpenFOAM, so the built-in pump and compressor now have a vaneless gap around the wheel and a rotating zone sized to the blades. Pump, compressor and fan now conserve mass exactly; the ducted fan blew backwards and now pushes the air to its outlet.
- Machines use stronger under-relaxation, at least two wall-refinement levels (thin blades), and report pressure rise, head and hydraulic power.

### Added
- **Mass-balance check** on every internal run: when the flow in and the flow out differ by more than 5 %, the results are shown as *not converged* instead of as numbers.

## [2.6.0] - 2026-12-03

### Internal flow in the wind tunnel
- **Flow type** at the top of the left bar: *External* (around the shape, as before) or *Internal* (through it). Internal flow is solved with OpenFOAM from the normal Run button, and the result shows in the main 3-D view: the part see-through, streamlines entering at the inlet, the streamline replay, and flow rate, pressure drop, loss coefficient and Reynolds number in the readout.
- **Click to set the inlet and outlets:** *Pick inlet* / *Pick outlet*, then click a face in the 3-D view; the whole flat face is selected (blue inlet, red outlets; several outlets allowed). *Auto: ends of axis* finds them for straight parts.
- **Built-in parts to try:** straight pipe, 90° elbow, 180° return bend, venturi meter, sudden expansion, T-junction (two outlets), **centrifugal pump with a six-blade impeller**, **turbocharger compressor with a ten-blade wheel** and an **axial fan in a duct**, each with its inlet, outlet, fluid and speed set. The machines come with their rotating impeller zone, which you can switch off.
- The separate *Internal flow* window is gone: everything is in the left bar.

## [2.5.1] - 2026-12-02

### Fixed
- **Streamline replay** no longer shows where the lines will go: the paths ahead of the moving fronts were drawn faintly as dots. Now only the flow already travelled is visible, every front has its marker, the colours span the speeds actually present, and the streamlines' legend no longer overlaps the replay's.

## [2.5.0] - 2026-12-02

Internal flow, pumps you can switch on and off, other fluids, and animated streamlines.

### Internal flow and pumps
- **Pipe system and pump** (Tools): pipes, bends, valves, filters and heat exchangers between two tanks with a pump; Darcy-Weisbach / Colebrook friction and fitting losses, pump and system curves, the operating point, efficiency, shaft power and NPSH; switch the pump on or off, simulate its start-up and run-down, and watch the flow move in an animated schematic. Branched networks from scripts (`pipes.solve_network`).
- **Live Flow Lab, inside:** ducts, sudden expansions, nozzles, venturis, orifice plates, half-open valves, dog-leg bends and a duct with a cylinder, with a **pump / fan switch** that spools the flow up and runs it down.
- **Internal flow with OpenFOAM** (Simulation): flow through a part from its inlet to its outlet (pipes, manifolds, valve bodies, pump and turbine housings) with wall layers, the pressure drop, the flow rate, the loss coefficient and a y+ check; an **impeller zone (MRF) you can switch on and off**; a 3-D view of the streamlines from the inlet, with a replay.
- **Turbocharger and centrifugal compressor:** compressor map with surge and choke, turbine matching, boost pressure, outlet temperature and the impeller velocity triangle.

### Fluids
- **17 fluids and your own:** water, sea water, oils, petrol, diesel, kerosene, glycol coolant, glycerol, R-134a, liquid nitrogen, hydrogen, helium, nitrogen, CO₂, natural gas and steam, with temperature-dependent properties (Tools ▸ Fluids). The wind tunnel, OpenFOAM and the pipe tools use the chosen fluid; liquids show the cavitation number and warn where the surface pressure would make them boil.

### Animated streamlines
- **Streamline replay** (Simulation ▸ Streamline replay): the lines start upstream and grow over and around the shape to where they end, coloured by speed or by how far the shape deflects them; **File ▸ Save streamline replay video** records it with a slow camera orbit.

### Accuracy
- **Engine calibration:** every OpenFOAM run is paired with an Instant-engine solve; Instant results show their typical difference from OpenFOAM on your geometries, and Tools ▸ Engine calibration plots the pairs.
- **Wall mesh check:** OpenFOAM results warn when y+ is outside the wall functions' range and suggest the first-cell height.
- **Validation report:** six new cases (pipe friction against Colebrook and Hagen-Poiseuille, the pump energy balance, cylinder vortex shedding at Re 100 against Williamson, water properties against NIST).

## [2.4.1] - 2026-12-01

### Fixed
- **NumPy 2.4:** new installs that picked up NumPy 2.4 (which removed `numpy.trapz`) failed in the propeller, boundary-layer, control-surface and solid-motor calculations; the program now uses `numpy.trapezoid` and needs NumPy 2.0 or later.
- **Roll damping** in the stability table now uses lifting-line theory instead of strip theory, which overestimated it by about 50 % (Cessna-class roll time constant 0.07 s, as published).
- **Icing:** droplet trajectories through the airfoil's potential flow replace the fitted impingement curve: the collection efficiency, its distribution and the impingement limits are now computed (mass-conserving, β ≤ 1).
- **Transonic wave drag** with shocks is now the surface-pressure drag less its subsonic leading-edge error, about 1.5× the earlier estimate and nearer Euler results.
- **Templates:** the drone and wind-turbine templates no longer replace the wind-tunnel model with an unrelated propeller.

### Improved
- **No more freezes:** the analysis tools compute in the background after the inputs settle; the transonic Mach sweep and the first download of the airfoil database run in the background too.
- **Reports and data:** every analysis tool adds its results table and charts to the combined report, and exports its curves as CSV.
- **Remote runs** can be cancelled, and the returned flow field opens in a 3-D window.
- **Performance view** also times solver functions that other modules import by name (e.g. the polar sweep).
- **Linux AppImage** works on stock Ubuntu / Debian without `python3-venv` (pip is bootstrapped); the macOS disk image builds on a supported runner.

## [2.4.0] - 2026-11-29

Twelve new analyses, structures and flying qualities, design-data tools, and a much broader workflow.

### Simulation
- **Wind turbines:** Betz-optimum blades, blade-element momentum with tip/hub losses and Buhl's high-thrust correction, CP against tip-speed ratio, the power curve and the annual energy from a Weibull wind distribution.
- **Rotorcraft:** helicopter and multicopter hover by BEMT (collective, figure of merit), forward-flight power and autorotation sink rates.
- **Transonic airfoils:** a transonic small-disturbance solver with Murman-Cole type-dependent differencing, which captures shock waves; surface pressures, shock position, wave drag, a drag-rise sweep and Korn's drag-divergence Mach number.
- **Noise:** propeller and rotor tones (Gutin) and broadband noise, with directivity and A-weighted levels.
- **Icing:** droplet collection, rime or glaze growth with runback horns, the iced shape, and the maximum-lift and drag penalty.
- **Aerodynamic heating:** recovery and radiation-equilibrium skin temperatures, heat flux and nose heating in steady high-speed flight.
- **Drones / eVTOL:** hover power and time, range, the battery mass for the longest flight and the motor Kv.
- **Sailplanes:** speed polar, MacCready speed-to-fly, cross-country speed and the best thermalling bank angle.

### Structures and stability
- **Wing loads and static aeroelasticity:** shear, bending moment, deflection and elastic twist under load, the divergence speed and a wing-box mass estimate.
- **Stability derivatives and flying qualities:** a derivative table from the geometry, the short-period, phugoid, roll, spiral and Dutch-roll modes, their MIL-F-8785C levels and the response to a sideslip.

### Design and data
- **Parametric aircraft builder:** fuselage, wing, tails and nacelles from sliders, into the wind tunnel or out as STL.
- **Export** to AVL and XFLR5 (vortex lattice), Selig `.dat` airfoils and an SU2 O-grid with a ready configuration.
- **UIUC airfoil database:** 1,600 measured sections, searchable by name, thickness and camber; open one in the airfoil analysis.
- **Fit a measured polar:** lift slope, zero-lift angle, CLmax, drag polar, span efficiency and aerodynamic centre with uncertainties.

### Workflow
- **Templates** (File ▸ New from template): light aircraft, sailplane, model rocket, drone and wind turbine.
- **Tutorials** (Help ▸ Tutorials): hands-on exercises for the wind tunnel, airfoils, the Supersonic and Nozzle labs, transonic flow and wind turbines.
- **Batch runs:** `main.py --batch script.py [args]` runs a script without a window.
- **Run on another computer:** send an OpenFOAM case over SSH, run it there and bring the results back.
- **Compare two project files**, side by side with their polars.
- **Plugins:** Python files in the data folder's `plugins` directory add menu commands and tool windows.
- **Performance view:** time per solver step and the CPU and GPU load, live.
- **Validation report:** 23 benchmark cases against measured data and exact solutions, written as a report.
- **Crash reporter:** an unexpected error shows a dialog that saves one zip (error, system details, logs) for support.
- **Languages:** menus in Romanian, German, Spanish and French (Preferences ▸ Appearance); a theme that follows Windows' light or dark mode.

### Distribution
- **Linux AppImage and macOS disk image** alongside the Windows installer.
- **Installer smoke test:** every release's installer is installed silently into a folder with spaces and the program is run before the release is published, so a broken setup like 2.3.0's cannot ship again.

## [2.3.1] - 2026-11-29

### Fixed
- **Installer:** the library setup failed straight away with "'...\AeroFlow' is not recognized" when the program folder's path contains a space (the default `AeroFlow Studio` folder always does), so no Python environment was built and the app could not start. Installing 2.3.1 over an existing copy repairs it; "AeroFlow Studio - repair libraries" in the Start menu also works.

## [2.3.0] - 2026-11-29

New analysis tools, design optimisation, scripting, sharing, units everywhere, accessibility and a portable version.

### Simulation
- **Polar corrections:** ground effect for takeoff and landing (McCormick, Helmbold), and wind-tunnel wall corrections (blockage, downwash, streamline curvature) to bring measured data to free air.
- **Unsteady aerodynamics:** pitching and plunging airfoils (Theodorsen) with dynamic-stall loops and pitch damping; gust response (Wagner, Küssner, Pratt's load factor); typical-section flutter and divergence (V-g and V-f diagrams).
- **Control surfaces:** flap effectiveness and hinge moments from the panel method, stick forces, aileron roll rate, rudder authority and the one-engine-out minimum control speed. The elevator power goes straight into Flight dynamics.
- **Propeller-wing interaction:** the slipstream's speed-up, contraction and swirl on a vortex-lattice wing; spanwise lift, lift and drag change, and the effect of the rotation direction.
- **Atmospheric entry:** Earth, Mars and Titan entries of the Supersonic Lab's blunt bodies (button in the lab); stagnation heating, g-load, the entry corridor and heat-shield sizing.
- **Engine cycles and hybrids (Nozzle Lab):**
  - a Cycle tab with the turbopump power balance of pressure-fed, electric-pump, gas-generator, staged-combustion and expander cycles;
  - a Hybrid tab with regression, port growth and the mixture-ratio shift.

### Design and optimisation
- **Shape optimisation:** reshapes an airfoil (NACA family or a free CST shape) for the best L/D, endurance or CL,max within thickness and moment limits, or a wing's taper and washout for the least drag with the stall kept off the tips.
- **Inverse airfoil design:** drag the pressure distribution you want (or start from a laminar rooftop); the program finds the airfoil.
- **Weight and balance:** loading sheet, CG envelope, standard loading cases, fuel-burn line and static margin.
- **Trajectory optimisation (Mission planner):**
  - the best pitch programme, with gravity, drag and steering losses;
  - the landing burn of a returning first stage.

### Data and workflow
- **Experimental data:** import CSV, TSV or XFOIL polars, shown on the charts with error bars and RMS differences; saved in projects.
- **Share on the local network:** give people a link to chosen reports, PDFs, charts and videos. It is read-only and nothing is uploaded.
- **Scripting console (Ctrl+Shift+J):** Python inside the program. `af.solve()`, `af.polar()`, the physics modules and NumPy.
- **Material and propellant libraries:** built-in entries plus your own, which you can import and export. They feed the heat-shield, tank and Nozzle Lab choices.
- **Units everywhere:** SI, Imperial, Mixed (knots and feet) or Custom per quantity, in every tool and lab input.

### Interface
- **Multi-monitor:** windows remember their screen. Move the active window to the next screen (Ctrl+Alt+Right), and pop a lab out of the main window or put it back.
- **Notes:** right-click any chart to pin a note or an arrow; pin labels on the 3-D view (Ctrl+Alt+N). Reports include them.
- **Animation export (Ctrl+Alt+R):** film any lab, tool or view as MP4 or GIF, opened by a title card.
- **Accessibility:**
  - colour-blind-safe colours and colour maps, or high contrast;
  - larger text;
  - a strong focus outline and F6 between panels;
  - screen-reader names for every input.

### Distribution
- **Portable version:** a zip with its own Python. It runs from any folder or USB stick, keeps everything in its `data` folder and installs nothing.

## [2.2.0] - 2026-11-28

Faster ways to work: batch runs, comparisons, combined reports, undo everywhere, labs inside the main window, saved layouts, a guided tour and one-click updates.

### Batch runs and comparisons
- **Design of experiments (Ctrl+Shift+E):** vary angle of attack, speed, sideslip and altitude together as a full factorial, a Latin hypercube or a central composite design. The results include:
  - main-effects charts;
  - a response map;
  - a fitted quadratic response surface with its R² and its optimum, which one click sends to the wind tunnel.

  Hundreds of runs take seconds, and the runs export to CSV.
- **Comparison mode:** *Pin result* now keeps the polar as well. The compare window (Ctrl+Shift+K) gains a **Polars** tab: A and B overlaid, difference charts (ΔCL, ΔCD, ΔCM, Δ(L/D)) and a table of key figures (CLmax, lift slope, zero-lift angle, minimum drag, best L/D, moment).

### Reports
- **Combined report (Ctrl+Shift+R):** one HTML and PDF document with a title page (your logo, author, organisation and notes) and a contents page. It has one section per workspace, lab or open tool:
  - the wind-tunnel result with its 3-D view;
  - the polar charts;
  - the labs and tool windows exactly as shown.

### Interface
- **Undo and redo in every tool window** (Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z), including added and removed table rows.
- **Labs inside the main window:** the Supersonic and Nozzle Labs open as pages beside the wind tunnel and are switched with the rail. A lab pauses when you leave it. Preferences ▸ Start-up switches back to separate windows.
- **Layouts (View ▸ Layouts):**
  - each workspace remembers its own panel arrangement;
  - built-in layouts: Default, Focus on the 3-D view, Wide analysis panel;
  - save and delete your own named layouts.
- **Guided tour:** a two-minute walk through the window at first start, and again from Help ▸ Take the tour.

### Updates
- **One-click updates:** *Update now* downloads the new installer, checks it against the SHA-256 checksum GitHub publishes, installs it silently into the same folder and restarts the program.

## [2.1.0] - 2026-11-28

New design tools, a much stronger airfoil analysis, a 3-D propeller view, and GPU acceleration on AMD and Intel graphics cards.

### GPU acceleration on any graphics card
- The Supersonic Lab, the Live Flow Lab and the Rocket Nozzle Lab now run on **AMD and Intel GPUs** through OpenCL (pyopencl, installed automatically). NVIDIA cards keep using CUDA.
- Same results as the CPU to round-off. Preferences and the labs show which GPU and which method (CUDA or OpenCL) are in use.

### Propeller
- **3-D view of the rotation and the airflow:** spinning blades, air particles, helical streamlines and the contracting slipstream tube, in real-time slow motion.
- The blade-element model now iterates on the induced velocity, so the thrust at zero forward speed is correct.

### Airfoil and wing
- **Boundary layer:** Thwaites laminar, Michel transition and Head turbulent methods, with Squire-Young drag. Friction and pressure drag, transition points, trip strips and a boundary-layer chart.
- **Stall from separation** (Kirchhoff), so the maximum lift and the shape of the stall are much closer to wind-tunnel data.
- **Mach number:** Kármán-Tsien pressures, critical Mach number, wave drag and the sonic Cp line. The wing tool also takes a Mach number.
- **High lift:** a slotted flap and a leading-edge slat, solved together as several bodies, with a stall check per element.

### New tools
- **Aircraft design workbench (Ctrl+Shift+D):** wing and tail sizing, neutral point and static margin, stability derivatives, thrust required and available (a propeller matched to the engine power, or a jet), climb, range and endurance. Presets included.
- **Mission planner (Ctrl+Shift+M):** stack stages, see the Δv of each and the payload to orbit, find the maximum payload and the best propellant split, and fly the ascent with a guided upper stage.
- **Engine library:** save engines from the Nozzle Lab and use them in the mission planner.
- **Flight dynamics:** the elevator power and the pitch damping can be estimated from the tail size and position.

### Labs
- **Supersonic Lab:** a 70° sphere-cone heat shield, a biconic entry body and a movable inlet centre-body (spillage or a swallowed shock).
- **Rocket Nozzle Lab:** throttle programmes (max-Q bucket, deep throttle, landing burn, pulses, ramp) and film cooling in the heat model.
- **Solid motors:** star, finocyl, moon-burner and C-slot grains, with a cross-section view of the burn-back.

### Projects and fixes
- Project files now save the Nozzle and Supersonic Labs and the inputs of every tool.
- Fixed a crash at start-up when the window had been closed maximised, and the saved panel layout is no longer reset at every start.
- Start-up is quicker: background warm-ups wait until the window is shown.

## [2.0.0] - 2026-11-28

The biggest update so far: a complete visual redesign and a new way to move around the program.

### New design
- **Graphite theme:** a calm, neutral dark design replaces the neon navy look. Surfaces, borders and text follow one consistent scale, and a single accent colour is used for actions and selection.
- **Accent colours:** choose Blue, Teal, Violet, Amber or Cyan in Preferences. Every view, chart, button and the logo follow it.
- **Light theme** redesigned to match.
- **Controls:**
  - solid primary buttons and quieter secondary buttons;
  - clean card headers (no more tinted bars) and underline tabs;
  - slim sliders with a white handle and compact toggle switches;
  - inputs use the interface font instead of a typewriter font;
  - thin scrollbars and refined menus and tooltips.
- **Charts:** lighter axes, a fainter grid and the interface font on every pyqtgraph chart.
- **3-D legends:** titles no longer overlap the numbers, and each legend has a translucent backing panel so it stays readable over streamlines.
- **New logo** (a NACA aerofoil at incidence turning the streamlines), a new splash screen and new icons for every workspace and tool.
- **HTML engineering report** restyled to match, and it prints cleanly on white paper.

### New way to work
- **Home screen:**
  - the workspaces (wind tunnel, polar, Live Flow Lab, Supersonic Lab, Rocket Nozzle Lab, your own model) and the engineering tools;
  - recent projects and models;
  - quick actions, the guide and what's new;
  - it opens at start-up, which you can turn off.
- **Navigation rail** down the left edge: Home, the three workspaces, both labs, the airfoil, wing and calculator tools, the guide and settings, one click each.
- **Command palette (Ctrl+K)** and a search box in the top bar: type part of any command, workspace or tool and press Enter. Fuzzy matching, shortcuts and menus are shown alongside.
- **Preferences (Ctrl+,):**
  - Appearance: theme with previews, accent, interface size;
  - Start-up: the Home screen and automatic update checks;
  - Performance: the compute device and the detected GPU.
- New shortcuts: **Alt+Home** (Home), **Ctrl+K** (palette), **Ctrl+,** (Preferences). The Help dialog lists all of them.

## [1.9.0] - 2026-11-27

### Added: aerospike nozzles
- **Annular aerospike** as a new divergent-section type, with a preset.
  - **Shape:** the plug is the ideal isentropic spike for the expansion ratio (Angelino's method), cut to a flat base at the plug length you choose. An annular chamber feeds an inclined, ring-shaped throat at the cowl lip.
  - **Planar mode** gives a **linear aerospike**.
- **Simulation:** the live solver handles the annular injector and the plug wall.
  - **Accuracy:** at 50 bar and sea level the simulated thrust is within about 4 % of theory, and the throat mass flow within 1 %.
  - **Base flow:** the recirculating flow behind the truncated base is visible in the views.
- **Theory: altitude compensation.** Below its design altitude the aerospike's jet boundary moves in, so it avoids overexpansion loss and flow separation. The Altitude tab draws a bell nozzle of the same ε for comparison.

### Added: rocket design tools in the Nozzle Lab
- **Motor tab:** BATES solid-motor internal ballistics through the current nozzle.
  - Burn-rate laws for APCP, KNSB, KNDX and double-base propellants, or your own.
  - Outputs: thrust curve, chamber pressure, Kn, total impulse, motor class (e.g. *K1050*), delivered Isp, and warnings (erosive burning, over-pressure).
  - **Size for the Lab's chamber pressure**, and **RASP .eng export** for OpenRocket and RockSim.
- **Flight tab:** the ascent of a rocket powered by the Lab's engine or the Motor tab's thrust curve.
  - Physics: a round Earth, the standard atmosphere, drag with a transonic rise, a gravity turn after a pitch-over speed.
  - An optional **upper stage** with a vacuum nozzle and horizontal steering.
  - Reports burnout, staging, max-Q, apogee, the Δv budget (gravity and drag losses), and the **orbit** (perigee and apogee) when one is reached.
- **Contour export:** CSV, a DXF drawing (it reads back as an imported contour), and a watertight **3-D-printable STL** in millimetres.
- **Video recording** now captures the 3-D view when it is showing.

### Added: Tools menu
- **Airfoil analysis** (Ctrl+Shift+A): Hess-Smith panel method for NACA 4-digit or imported airfoils.
  - Outputs: pressure distribution, lift curve (inviscid and a viscous estimate), pitching moment, a stall estimate (Valarezo-Chin), a drag polar, and CSV export.
  - Agreement with published data: NACA 0012 at 0° has Cp,min −0.41; NACA 2412 has a zero-lift angle of −2.1°.
- **Wing analysis** (Ctrl+Shift+W): Prandtl lifting line with section data from the panel method.
  - Outputs: spanwise lift against elliptic loading, induced drag, span efficiency, where the wing stalls first (washout moves it inboard), the wing's CL,max and best L/D.
- **Aero calculator** (Ctrl+Shift+U): the standard atmosphere at any altitude and ISA + ΔT, Mach, Reynolds, dynamic pressure, equivalent airspeed, and wing lift and stall speed.
- Flight dynamics and the propeller tool are also listed under Tools.

### Fixed
- Chart titles in the Nozzle Lab's analysis panel wrapped into a narrow column; they now use the full width.
- The Heat tab's inputs each get a full-width row, so their labels are no longer clipped.

## [1.8.0] - 2026-11-27

### Added: Rocket Nozzle Lab design tools
- **Propellant mixture ratio (O/F):** each propellant's chamber temperature, γ and molar mass follow the O/F you set; a sweep marks the best-Isp ratio (kerolox about 2.3).
- **Heat transfer and cooling:** Bartz wall heat flux along the nozzle with regenerative, radiation-cooled, mixed (regenerative chamber plus radiation-cooled extension) or adiabatic walls. The 3-D hot-wall glow uses this wall temperature.
- **Flow separation:** the Schmucker criterion is drawn on the wall pressure profile, and the predicted separation point is reported.
- **Expansion-ratio optimiser:** finds the expansion ratio with the best Isp at one altitude, or averaged over an altitude range, optionally rejecting ratios that would separate at the lowest altitude.
- **Noise estimate** (NASA SP-8072): overall sound level against distance and direction, and the spectrum peak.
- **Ascent profile:** flies the engine from sea level to a chosen altitude while the simulation runs, and plots simulated thrust against theory.
- **Engine comparison** of saved designs side by side, and a **PDF report** with the charts and results.
- **Dual-bell nozzles** that switch between a low-altitude and a high-altitude mode, and **imported contours** from CSV, TXT or DXF files.
- **Auto grid resolution:** picks the smallest grid that puts at least 12 cells across the throat.
- **Undo / redo** (Ctrl+Z / Ctrl+Y) and engine design files (`.aeronozzle`, Ctrl+S / Ctrl+O).

### Added: visuals
- Afterburning in the mixing layer for fuel-rich exhausts, bloom on the bright core, smoke for solid motors.
- 3-D tracer particles that follow the exhaust and the entrained air.

### Added: new tools
- **Propeller analysis** (*Simulation ▸ Propeller analysis*): blade-element momentum theory with Prandtl tip and hub losses. It gives thrust, power and efficiency curves against advance ratio and the loading along the blade, and can build the propeller in 3-D.
- **Flight dynamics** (*Simulation ▸ Flight dynamics*): from the computed polar, trims the aircraft (angle of attack and elevator) and finds the short-period and phugoid modes. It simulates the response to an elevator pulse or a gust and adds plain-language handling notes.
- **CAD import:** STEP, IGES and BREP files are meshed with gmsh and converted from millimetres to metres.
- **OpenFOAM options:** a choice of turbulence model (k-ω SST, Spalart-Allmaras, realizable or standard k-ε, laminar), extra surface refinement and wake refinement.

### Improved
- **Speed:** GPU kernels are compiled during setup, so the first run starts at once. A single-precision GPU option makes the Supersonic Lab about 5.8x faster, with the same drag coefficient to five digits.
- **Usability:**
  - a light theme and an interface-size setting (*View ▸ Appearance*);
  - an in-app guide (F1 in the Nozzle Lab, Shift+F1 elsewhere);
  - problem reports now bundle the log files.

### Not included
- **Two-gas (mixture) exhausts, engine clusters and local grid refinement.** These need a multi-species solver, a 3-D solver and a non-uniform grid respectively; the Nozzle Lab's solver is 2-D, single-gas and uniform. The Auto grid above is the part of local refinement that fits the current solver.
- **Aerospike nozzles** need an annular inlet and an inner plug wall, which the solver does not support yet.

## [1.7.2] - 2026-11-27

### Fixed: Rocket Nozzle Lab layout
- **The control panel was too narrow and could hardly be widened**, which clipped some inputs.
  - **Cause:** long, non-wrapping chart titles forced the analysis panel to at least ~590 px.
  - **Fix:** the titles are now short and wrap, and their explanations moved into the notes under the charts, so the analysis panel can shrink to 260 px. The control panel can no longer be squeezed below the width its inputs need, and it can be dragged much wider.
- **Panel buttons:** *Hide controls* and *Hide analysis* buttons beside the 2-D / 3-D switch give the flow view, or the controls, the whole width.
- **Screen fit:** the window and the starting panel widths fit the screen (a 1920-pixel display at 125 % scaling included).
- **Remembered layout:** panel widths and visibility carry over between sessions.

## [1.7.1] - 2026-11-26

### Improved: smoother, more realistic 3-D nozzle view
- **No more rings:** the solution is revolved with linear interpolation in radius instead of nearest-row lookup, removing the concentric "wood-grain" rings. A compiled, parallel kernel fills the voxels (21 million in about 9 ms) straight into VTK's memory.
- **Smoother updates:** the view updates about 10 times a second instead of 4. Voxels are up to 2.5x finer, ray steps are finer, interpolation is linear, the nozzle shell is tessellated twice as finely with crease-aware normals, and the cut faces use filtered, mip-mapped textures.
- **More realistic:**
  - a night-time background for the exhaust glow, so the flame is the light source;
  - a more translucent flame with lifted mid-tones, so the bright core and shock diamonds shine through the cooler outer layer as in photographs;
  - a warm key light on brushed-steel walls;
  - **hot nozzle glow:** the wall takes a blackbody colour from its estimated temperature (half the local gas temperature; the chamber is treated as regeneratively cooled), as on radiation-cooled nozzle extensions. It can be switched off in the 3-D toolbar.

## [1.7.0] - 2026-11-26

### Added: 3-D view in the Rocket Nozzle Lab
- **A 2-D section / 3-D view switch** above the canvas. The 3-D view revolves the live solution about the nozzle axis (a planar nozzle is extruded across its width instead) and follows the selected field while the engine runs.
- **Volume mode:** GPU volume rendering of the exhaust plume, with the surrounding air transparent. The shock diamonds and Mach disks appear as a glowing 3-D body, and the nozzle is drawn as a 270° cut-away shell so the white-hot chamber and the throat stay visible. The voxels are concentrated on the plume and re-fitted as it grows.
- **Cut-away mode:** a 90° notch out of the engine and plume. The field is painted on both cut faces (still air is see-through for the glow), and the plume boundary (50 % exhaust) is a translucent revolved surface.
- **Camera presets** (side, three-quarter, from behind, nozzle close-up) with mouse orbit and zoom. *Snapshot* saves the 3-D view when it is shown.
- The 2-D view skips drawing while it is hidden, so the solver keeps the time.

## [1.6.1] - 2026-11-26

### Improved: Rocket Nozzle Lab speed (about 9x faster start-ups)
- **Single-precision GPU kernels**, the new default. They are 6.4x faster per step on consumer GPUs, which have few double-precision units: 0.25 ms instead of 1.6 ms per step on the default grid. Results agree with double precision to about 0.1 %. *GPU precision: Double (exact)* in the Simulation card keeps the old kernels, which match the CPU exactly. Time and time step stay in double precision, so long runs do not drift.
- **Larger stable time step** (CFL 0.7 instead of 0.5). All eight presets stay stable, and their thrust, mass flow and exit Mach number are unchanged.
- **Faster measurement:** vectorised shock-cell detection (6.5x) and wall-pressure binning.
- **Stricter steady-state indicator:** it also requires the throat and exit mass flows, and the wall thrust and exit-plane thrust, to agree. A start-up plateau with the starting shock still in the nozzle no longer counts as steady.

## [1.6.0] - 2026-11-26

### Added: Rocket Nozzle Lab (Ctrl+5)
- **Rocket engine nozzle and exhaust plume, live from ignition.** It solves the compressible Euler equations, axisymmetric or planar, on the GPU or the CPU. Ignition and shut-down ramps, live throttling, and live changes of altitude and flight Mach number.
- **Everything is editable:**
  - propellant (9 presets or custom γ, molar mass and chamber temperature);
  - chamber pressure or mass flow;
  - throat, exit and chamber diameters, chamber length, convergent angle;
  - a Rao bell, conical or sonic contour with its angles, throat radii, wall thickness and a vehicle body;
  - ISA altitude or ambient pressure and temperature;
  - grid and plume region.

  Eight engine presets are included.
- **Views:** exhaust glow (flame colour by propellant), Mach number, pressure relative to ambient, temperature, velocity, density, schlieren and exhaust fraction.
- **Overlays:** the sonic line, detected Mach disks and shock cells, the theoretical shock-cell spacing, the separation point and streamlines. Hover for local values.
- **Results against 1-D theory:**
  - thrust as the force on the chamber and nozzle, with the exit-plane and base-pressure contributions;
  - Isp, CF, c*, mass flow and the exit state;
  - the expansion regime, the Summerfield separation point, the 1-D normal-shock position;
  - shock-cell length (Prandtl–Pack), the Mach-disk position (Ashkenas–Sherman) and the supersonic core length.
- **Charts:** thrust, chamber pressure and mass flow from ignition; centre-line, exit-plane and wall-pressure profiles; thrust and Isp against altitude; the nozzle contour.
- **Exports:** CSV (table, histories, profiles), PNG snapshots and MP4 video.
- **Numerics:**
  - cut-cell (embedded-boundary) walls: exactly conservative, with the exact piston wall pressure;
  - an axisymmetric finite-volume update that keeps a gas at rest exactly at rest;
  - a non-reflecting characteristic injector inlet and an entrainment far field;
  - CUDA kernels whose boundary parameters live in device memory, so throttling never rebuilds the CUDA graphs.

## [1.5.1] - 2026-11-25

### Fixed
- **OpenFOAM polar sweeps** crashed as soon as you confirmed the sweep. They now run again, including compressible and rotating-propeller sweeps.

## [1.5.0] - 2026-11-25

### Added: 3-D visualization
- **Mouse tools**:
  - **Point probe:** click to read the local speed, Cp, total pressure and vorticity.
  - **Line probe:** two clicks plot the flow along the line, with CSV export.
  - **Seed:** click to release a bundle of streamlines from that spot (for example at a wing tip, to see the tip vortex).
- **Surface oil-flow streaks:** the direction of the air right at the skin, showing attachment and separation lines and tip roll-up.
- **Three orthogonal slices** and an animated **slice sweep**.
- **λ2 vortex criterion** for vortex-core isosurfaces, next to Q.
- **Lock colour ranges**, so two results are coloured on the same scale.
- **Spanwise Cp sections:** chordwise pressure at chosen span stations, with the cuts drawn on the model.
- **Compare results:** pin a result, then view it side by side with the current one. The two views share a camera and colour scales, with a table of coefficient differences and a ΔCp surface.
- **Exports:**
  - transparent-background 4K screenshots;
  - MP4 video (in addition to GIF);
  - the flow field, surface and streamlines as VTK for **ParaView**, plus *Open in ParaView*.
- **Camera bookmarks:** Ctrl+Alt+1…3 saves a view, Alt+1…3 returns to it.

### Added: analysis
- **Parametric study:** sweep sideslip, speed (Reynolds and Mach), altitude or angle of attack, with charts, a table and CSV export.
- **Stability:** lift-curve and pitching-moment slopes, neutral point, static margin and trim angle from every polar.
- **Lifting-line theory overlay** on the polar charts (Helmbold lift slope and ideal drag polar), for validation at a glance.
- **Grid convergence check:** solves on three grids and reports a Richardson-extrapolated value and the GCI (Celik et al. 2008).
- **Compressibility:** Kármán-Tsien correction of the surface pressures, and a warning once the flow turns locally supersonic.
- **Ground effect** (image method) with a ground-height h/b control.
- **Flaps and ailerons:** deflect plain control surfaces on any wing (hinge position, span range, angle), with undo.

### Added: OpenFOAM
- **Polar sweeps with OpenFOAM:** the mesh is built once, then one solver run per angle.
- **Skin friction Cf and y⁺** on the body (*Surface shows*), with a warning when y⁺ is outside the wall-function range.
- **checkMesh** summary after meshing, a **boundary-layer count** control, and a live **CL / CD convergence** chart.
- **Compressible air** (`fluid` / rhoSimpleFoam, perfect gas, freestream far field). It switches on automatically from Mach 0.3 and adds a local **Mach number** field.
- **Transient runs** (PIMPLE with a Courant-adaptive time step and saved frames) with a **player**: frame slider and Play, CL and CD against t*, and the **Strouhal number** of vortex shedding.
- **Rotating propellers and rotors** (MRF zone built with createZones or topoSet): thrust, torque, power, advance ratio J, CT, CP and efficiency. Includes a built-in **propeller** geometry preset.

### Added: Labs
- **Airfoil coordinate files** (`.dat`, Selig and Lednicer formats) in the Live Flow Lab and the Supersonic Lab.
- **Time-averaged and RMS-fluctuation fields** in the Live Flow Lab.
- **Supersonic inlet** (ramp + cowl): the cowl is placed for shock-on-lip at the design Mach number.
- **GPU-only Extreme grids**, and **MP4 recording** of both Labs.

### Added: application
- **Project files (`.aeroflow`):** save and reopen a whole session (geometry, conditions, settings, camera, polar). The installer associates `.aeroflow` files with the app.
- **PDF reports** (A4, print-friendly) alongside HTML.
- **Units:** SI or Imperial (kt, ft, °F, lbf).

### Fixed
- OpenFOAM 12+ iteration counting (`Time = 1s`): the residual and coefficient histories were collapsed onto one point.
- A test now imports every UI module, so a broken UI file can't pass the suite.

## [1.4.1] - 2026-11-25

### Added
- **Update check:** *Help ▸ Check for updates…*. An automatic check runs at most once a day and can be turned
  off in the Help menu. When a newer release exists, a status-bar button opens its release notes and
  **Download and install** fetches and starts the new installer. The only data sent is a generic
  `AeroFlow-Studio/<version>` user agent.
- **About and system report:** *Help ▸ About* and a new *System* tab with versions, GPU and compute back-ends,
  plus *Copy to clipboard*. Your home folder is shown as `~`.
- **Report a problem:** opens a pre-filled GitHub issue in your browser. Nothing is sent until you submit it.
- **File ▸ Open recent** (the last 10 models).
- **Installer:**
  - An optional "Open with" entry for `.stl`, `.obj`, `.ply` and `.off` files. It doesn't change your default app.
  - The library setup output is saved to `setup.log`.
  - Setup checks for an internet connection first and explains the problem when there is none.
  - Silent installs return exit code 10 when the library setup fails.
- Continuous integration: tests and lint on every push, and the installer is built and attached to a GitHub
  release whenever a `v*` tag is pushed.

### Fixed
- The installer no longer depends on `cmd` searching the current folder (fails on PCs with
  `NoDefaultCurrentDirectoryInExePath`).
- Silent installs could hang on an error message box.
- OS name in reports: Windows 11 was shown as Windows 10.

## [1.4.0] - 2026-11-24

### Added
- **GPU (CUDA) acceleration** for the Live Flow Lab and the Supersonic Lab, with an Auto / GPU / CPU compute
  device setting (*Simulation ▸ Compute device* or the Lab panels).
  - Supersonic Lab: about 60 FPS on the Fast to Detailed grids, up from about 13 FPS.
  - Live Flow Lab: 60 FPS on every grid, with 10–25× more steps per second.
- Pipelined frames: the next batch of solver steps runs while the current frame is drawn.
- Windows installer (`AeroFlowStudio-Setup-<version>.exe`) and native launcher (`AeroFlow Studio.exe`).

### Fixed
- OpenFOAM results now show the surface pressure (Cp) on the body.
- The Supersonic Lab's sonic line is drawn by a vectorised contour (it previously cost up to ~95 ms per frame).

### Changed
- OpenFOAM's default number of CPU cores is the physical cores minus one.

## [1.3.0]

- CFD wind tunnel, Live Flow Lab (lattice Boltzmann) and Supersonic Lab (compressible Euler).
