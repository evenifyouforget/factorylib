import argparse

from numpy import inf

from factorylib.diagram import build_graph, render_graph
from factorylib.fractions import snap_multiples
from factorylib.material import GAS, HIDDEN, LIQUID, SOLID, VIRTUAL, Material, Recipe
from factorylib.optimize import solve
from factorylib.report import print_report

NO_EVENT = "none"
CHUBBY_LUNG_EVENT = "chubby-lung"

# Affects efficiency of Forge of Luminance
LUMINANCE_BELTS_PER_ARRAY = 5
LUMINANCE_CELLS_PER_BELT = 5


def calculate_array_efficiency() -> tuple[list[float | None], list[float | None]]:
    """
    Between every pulse, 5 new items pass in, and 5 oldest items pass out.
    """
    array_efficiency_light_dark = [None, 0.2, 0.4, 0.6, 1.0]
    array_efficiency_eq = [None, None, 0.4, None, 0.8]

    def modify_efficiency_by_belts(eff: float | None) -> float | None:
        if eff is None:
            return None
        final_eff = 0
        for phase in range(5):
            num_hits = (LUMINANCE_CELLS_PER_BELT + phase) // 5
            final_eff += 0.2 * (1 - (1 - eff) ** num_hits)
        return final_eff

    array_efficiency_light_dark = list(
        map(modify_efficiency_by_belts, array_efficiency_light_dark)
    )
    array_efficiency_eq = list(map(modify_efficiency_by_belts, array_efficiency_eq))
    return array_efficiency_light_dark, array_efficiency_eq


def optimize(
    all_materials,
    all_recipes,
    material_to_maximize,
    force_fractions=False,
    graph_outfile=None,
):
    """Solve, print the report, and (if requested) render a Graphviz diagram.

    Thin orchestration over the reconciled library: :func:`factorylib.optimize.solve`
    does the MILP solve, :func:`factorylib.fractions.snap_multiples` snaps the
    raw multiples to readable fractions, :func:`factorylib.report.print_report`
    prints the same markdown-ish report this function used to build inline,
    and :func:`factorylib.diagram.build_graph`/``render_graph`` render the
    same Graphviz diagram this function used to build inline.
    """
    result = solve(all_materials, all_recipes, material_to_maximize)
    multiples = snap_multiples(result.multiples, force_fractions=force_fractions)
    print_report(result, multiples)
    if graph_outfile:
        dot = build_graph(result, multiples)
        render_graph(dot, graph_outfile)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-f",
        "--force-fractions",
        action="store_true",
        help=(
            "Forces all printed quantities to be an exact fraction, even if "
            "the original quantity may not be near any simple fraction. "
            "Results in an approximately satisfiable solution that is "
            "easier to build."
        ),
    )
    parser.add_argument(
        "-t",
        "--target",
        choices=["sellable", "mixed"],
        help="Which goal to optimize for",
    )
    parser.add_argument("-o", "--graph-outfile", help="File to render graph to")
    parser.add_argument(
        "-O",
        "--originium-ore",
        type=float,
        default=540.0,
        help="Originium Ore supply, in items/min",
    )
    parser.add_argument(
        "-F",
        "--ferrium-ore",
        type=float,
        default=120.0,
        help="Ferrium Ore supply, in items/min",
    )
    parser.add_argument(
        "-C",
        "--cuprium-ore",
        type=float,
        default=420.0,
        help="Cuprium Ore supply, in items/min",
    )
    parser.add_argument(
        "-I",
        "--inergen",
        type=float,
        default=460.0,
        help="Inergen supply, in items/min",
    )
    parser.add_argument(
        "-X",
        "--xiragen",
        type=float,
        default=100.0,
        help="Xiragen supply, in items/min",
    )
    parser.add_argument(
        "-T",
        "--test-area-max-multiples",
        type=float,
        default=0.0,
        help=(
            "Cap on the Test Area Purification Node recipe (30 Sewage -> 1 "
            "Xircon Effluent). 0 (the default) disables it entirely. 12 is "
            "the true in-game value."
        ),
    )
    parser.add_argument(
        "-J",
        "--enable-jincao",
        action="store_true",
        help=(
            "Enable the Jincao Drink/Tea sell recipes and the Jincao -> "
            "Carbon refine option. Off by default: Jincao ties with Yazhen "
            "economically (same Filling/Packaging Unit capacity, same $ "
            "per part), so enabling it just lets the solver return mixed "
            "Yazhen/Jincao solutions worth the same $ as a pure-Yazhen one "
            "but harder to build. Jincao would only be a genuine "
            "improvement if sharing a reactor with Yazhen saved power, "
            "which this model doesn't represent."
        ),
    )
    parser.add_argument(
        "-M",
        "--max-forges",
        type=int,
        default=12,
        help=(
            "Number of Forge of the Sky buildings, split (as an integer "
            "choice) between its competing recipes."
        ),
    )
    parser.add_argument(
        "-D",
        "--dollar-goal",
        type=float,
        default=1600.0,
        help="'-t mixed' only: $/min target for the Prosperity Points stock-bill goal.",
    )
    parser.add_argument(
        "-B",
        "--blue-cert-goal",
        type=float,
        default=0.0,
        help="'-t mixed' only: bc/min target for the Prosperity Points blue-cert goal. "
        "0 disables it. 'blue cert' is a stand-in for whatever the "
        "current event's currency is called.",
    )
    parser.add_argument(
        "-E",
        "--event",
        choices=[NO_EVENT, CHUBBY_LUNG_EVENT],
        default=NO_EVENT,
        help="Turns on limited-time event formulas",
    )
    parser.add_argument(
        "-P",
        "--power-goal",
        type=float,
        default=2500.0,
        help="'-t mixed' only: W target for the Prosperity Points excess-power goal.",
    )
    parser.add_argument(
        "-L",
        "--allow-forge-of-luminance",
        action="store_true",
        help="Enable the Forge of Luminance (needed for all 1.7 deliverables)",
    )
    parser.add_argument(
        "-z",
        "--nwez-rebuilding-goals",
        choices=["off", "nonzero", "max"],
        default="off",
        help="Enable the North Wuling Exclusion Zone Rebuilding goal from 1.7 "
        "(30/min CuPKG Luminarite Component, 30/min CuPKG Heavy IC, "
        "60/min Lucidolite Energy Brick)",
    )
    parser.add_argument(
        "-d",
        "--enable-sellable-diversity-penalty",
        action="store_true",
        help="Limit the amount that a sellable can sell at full price, "
        "as a fraction of the dollar goal",
    )
    args = parser.parse_args()
    PMIN = "/min"
    goal_material = WulingStockBill = Material(name="$", unit=PMIN, tags=VIRTUAL)
    BlueCert = Material(name="bc", unit=PMIN, tags=VIRTUAL)
    Watt = Material(name="W", tags=VIRTUAL + HIDDEN)

    def std_alloc(name, additional_tags=""):
        return Material(name=f"Allocation: [{name}]", tags=VIRTUAL + additional_tags)

    ForgeAllocation = std_alloc("Forge of the Sky")
    MetatransferAllocation = std_alloc("Metatransfer")

    def std_solid(name):
        return Material(name=name, unit=PMIN, tags=SOLID)

    def std_liquid(name):
        return Material(name=name, unit=PMIN, tags=LIQUID)

    def std_gas(name):
        return Material(name=name, unit=PMIN, tags=GAS)

    OriginiumOre = std_solid("Originium Ore")
    AmethystOre = std_solid("Amethyst Ore")
    FerriumOre = std_solid("Ferrium Ore")
    CupriumOre = std_solid("Cuprium Ore")
    Buckflower = std_solid("Buckflower")
    Citrome = std_solid("Citrome")
    Aketine = std_solid("Aketine")
    Sandleaf = std_solid("Sandleaf")
    Yazhen = std_solid("Yazhen")
    Jincao = std_solid("Jincao")
    BuckflowerSeed = std_solid("Buckflower Seed")
    CitromeSeed = std_solid("Citrome Seed")
    AketineSeed = std_solid("Aketine Seed")
    SandleafSeed = std_solid("Sandleaf Seed")
    YazhenSeed = std_solid("Yazhen Seed")
    JincaoSeed = std_solid("Jincao Seed")
    BuckflowerPowder = std_solid("Buckflower Powder")
    CitromePowder = std_solid("Citrome Powder")
    AketinePowder = std_solid("Aketine Powder")
    SandleafPowder = std_solid("Sandleaf Powder")
    YazhenPowder = std_solid("Yazhen Powder")
    JincaoPowder = std_solid("Jincao Powder")
    Cuprium = std_solid("Cuprium")
    CupriumPowder = std_solid("Cuprium Powder")
    Ferrium = std_solid("Ferrium")
    FerriumPowder = std_solid("Ferrium Powder")
    Amethyst = std_solid("Amethyst Fiber")
    AmethystPowder = std_solid("Amethyst Powder")
    OriginiumPowder = std_solid("Originium Powder")
    Carbon = std_solid("Carbon")
    CarbonPowder = std_solid("Carbon Powder")
    Origocrust = std_solid("Origocrust")
    OrigocrustPowder = std_solid("Origocrust Powder")
    DenseOrigocrustPowder = std_solid("Dense Origocrust Powder")
    PackedOrigocrust = std_solid("Packed Origocrust")
    DenseOriginiumPowder = std_solid("Dense Originium Powder")
    DenseFerriumPowder = std_solid("Dense Ferrium Powder")
    Steel = std_solid("Steel")
    CrystonPowder = std_solid("Cryston Powder")
    CrystonFiber = std_solid("Cryston Fiber")
    DenseCarbonPowder = std_solid("Dense Carbon Powder")
    StabilizedCarbon = std_solid("Stabilized Carbon")
    Xiranite = std_solid("Xiranite")
    HeavyXiranite = std_solid("Heavy Xiranite")
    Xircon = std_solid("Xircon")
    Hetonite = std_solid("Hetonite")
    CupriumBottle = std_solid("Cuprium Bottle")
    FerriumBottle = std_solid("Ferrium Bottle")
    AmethystBottle = std_solid("Amethyst Bottle")
    SteelBottle = std_solid("Steel Bottle")
    CrystonBottle = std_solid("Cryston Bottle")
    HetoniteBottle = std_solid("Hetonite Bottle")
    CupriumPart = std_solid("Cuprium Part")
    FerriumPart = std_solid("Ferrium Part")
    AmethystPart = std_solid("Amethyst Part")
    SteelPart = std_solid("Steel Part")
    CrystonPart = std_solid("Cryston Part")
    HetonitePart = std_solid("Hetonite Part")
    CupriumBottlefilledwithYazhenSolution = std_solid(
        "Cuprium Bottle filled with Yazhen Solution"
    )
    CupriumBottlefilledwithJincaoSolution = std_solid(
        "Cuprium Bottle filled with Jincao Solution"
    )
    YazhenSyringeA = std_solid("Yazhen Syringe A")
    JincaoTea = std_solid("Jincao Tea")
    IndustrialExplosive = std_solid("Industrial Explosive")
    LCValleyBattery = std_solid("LC Valley Battery")
    SCValleyBattery = std_solid("SC Valley Battery")
    HCValleyBattery = std_solid("HC Valley Battery")
    FerriumBottlefilledwithYazhenSolution = std_solid(
        "Ferrium Bottle filled with Yazhen Solution"
    )
    YazhenSyringeC = std_solid("Yazhen Syringe C")
    FerriumBottlefilledwithJincaoSolution = std_solid(
        "Ferrium Bottle filled with Jincao Solution"
    )
    JincaoDrink = std_solid("Jincao Drink")
    LCWulingBattery = std_solid("LC Wuling Battery")
    SCWulingBattery = std_solid("SC Wuling Battery")
    GroundBuckflowerPowder = std_solid("Ground Buckflower Powder")
    GroundCitromePowder = std_solid("Ground Citrome Powder")
    FerriumComponent = std_solid("Ferrium Component")
    CrystonComponent = std_solid("Cryston Component")
    AmethystComponent = std_solid("Amethyst Component")
    XiraniteComponent = std_solid("Xiranite Component")
    CupriumComponent = std_solid("Cuprium Component")
    HetoniteComponent = std_solid("Hetonite Component")
    Pyrrolite = std_solid("Pyrrolite")
    PyrrolitePart = std_solid("Pyrrolite Part")
    CupriumCanister = std_solid("Cuprium Canister")
    PyrroliteComponent = std_solid("Pyrrolite Component")
    SeparatorCore = std_solid("Separator Core")
    ProtoXiranCuprium = std_solid("Proto Xiran-Cuprium")
    ProtoXiranCupriumPart = std_solid("Proto Xiran-Cuprium Part")
    ProtoChubbyLungHeavyShell = std_solid("Proto Chubby Lung Heavy Shell")
    ProtoChubbyLungShell = std_solid("Proto Chubby Lung Shell")
    ProtoXiranite = std_solid("Proto Xiranite")
    ProtoHeavyXiranite = std_solid("Proto Heavy Xiranite")
    ProtoXiranCupriumFrame = std_solid("Proto Xiran Cuprium Frame")
    ProtoCupriumFrame = std_solid("Proto Cuprium Frame")
    HeavyXiraniteChubbyLung = std_solid("Heavy Xiranite Chubby Lung")
    XiraniteChubbyLung = std_solid("Xiranite Chubby Lung")
    Luminarite = std_solid("Luminarite")
    LCuprium = std_solid("L-Cuprium")
    Turbidarite = std_solid("Turbidarite")
    TCuprium = std_solid("T-Cuprium")
    Equiranite = std_solid("Equiranite")
    Equiprium = std_solid("Equiprium")
    LCupriumPart = std_solid("L-Cuprium Part")
    TCupriumPart = std_solid("T-Cuprium Part")
    Lucidolite = std_solid("Lucidolite")
    LucidolitePart = std_solid("Lucidolite Part")
    CuPKGLuminariteComponent = std_solid("CuPKG Luminarite Component")
    CuPKGHeavyIC = std_solid("CuPKG Heavy IC")
    LucidoliteEnergyBrick = std_solid("Lucidolite Energy Brick")
    HCWulingBattery = std_solid("HC Wuling Battery")

    Water = std_liquid("Water")
    Acid = std_liquid("Acid")
    Sewage = std_liquid("Sewage")
    YazhenSolution = std_liquid("Yazhen Solution")
    JincaoSolution = std_liquid("Jincao Solution")
    LiquidXiranite = std_liquid("Liquid Xiranite")
    LiquidHeavyXiranite = std_liquid("Liquid Heavy Xiranite")
    CupriumSolution = std_liquid("Cuprium Solution")
    XirconEffluent = std_liquid("Xircon Effluent")
    InertXirconEffluent = std_liquid("Inert Xircon Effluent")
    HetoniteSolution = std_liquid("Hetonite Solution")

    Inergen = std_gas("Inergen")
    Aquagen = std_gas("Aquagen")
    Acridgen = std_gas("Acridgen")
    Xiragen = std_gas("Xiragen")
    HeavyXiragen = std_gas("Heavy Xiragen")
    CupriumGas = std_gas("Cuprium Gas")
    HetoniteGas = std_gas("Hetonite Gas")
    PyrroliteGas = std_gas("Pyrrolite Gas")
    ProtoXiranCupriumGas = std_gas("Proto Xiran-Cuprium Gas")
    CleanLucidoliteGas = std_gas("Clean Lucidolite Gas")
    TurbidLucidoliteGas = std_gas("Turbid Lucidolite Gas")
    EquipriumGas = std_gas("Equiprium Gas")
    Equiragen = std_gas("Equiragen")

    StableENV = Material(name="Stable ENV", tags=VIRTUAL)
    HumidENV = Material(name="Humid ENV", tags=VIRTUAL)
    AcridENV = Material(name="Acrid ENV", tags=VIRTUAL)
    XiraniteENV = Material(name="Xiranite ENV", tags=VIRTUAL)

    SingleArray = Material(name="Pre-Stack Array", tags=VIRTUAL)
    TNArrayUntyped = [None] + [
        Material(name=f"T{i} Array (untyped)", tags=VIRTUAL) for i in range(1, 5)
    ]
    TNArrayLight = [None] + [
        Material(name=f"L-Array T{i}", tags=VIRTUAL) for i in range(1, 5)
    ]
    TNArrayDark = [None] + [
        Material(name=f"D-Array T{i}", tags=VIRTUAL) for i in range(1, 5)
    ]
    TNArrayEq = [None] + [
        None,
        Material(name="E-Array T2", tags=VIRTUAL),
        None,
        Material(name="E-Array T4", tags=VIRTUAL),
    ]
    TNBeltLight = [
        (
            None
            if TNArrayLight[i] is None
            else Material(name=f"Belt in L-Array T{i}", tags=VIRTUAL)
        )
        for i in range(5)
    ]
    TNBeltDark = [
        (
            None
            if TNArrayDark[i] is None
            else Material(name=f"Belt in D-Array T{i}", tags=VIRTUAL)
        )
        for i in range(5)
    ]
    TNBeltEq = [
        (
            None
            if TNArrayEq[i] is None
            else Material(name=f"Belt in E-Array T{i}", tags=VIRTUAL)
        )
        for i in range(5)
    ]

    array_efficiency_light_dark, array_efficiency_eq = calculate_array_efficiency()

    all_recipes = []
    all_recipes.append(
        Recipe(
            expression=args.originium_ore * OriginiumOre
            + args.ferrium_ore * FerriumOre
            + args.cuprium_ore * CupriumOre
            + args.inergen * Inergen
            + args.xiragen * Xiragen
            + args.max_forges * ForgeAllocation
            + 1 * MetatransferAllocation,
            name="Starting Materials",
            max_multiples=1,
        )
    )

    # Array stacking mechanics + passing belt through array mechanics
    for i in range(1, 5):
        all_recipes.append(
            Recipe(
                expression=TNArrayUntyped[i] - SingleArray * i,
                name=f"Commit to stacking {i}x",
                integer_only=True,
            )
        )
        all_recipes.append(
            Recipe(
                expression=TNArrayLight[i] - TNArrayUntyped[i],
                name=f"Commit to typing T{i} as L",
                integer_only=True,
            )
        )
        all_recipes.append(
            Recipe(
                expression=TNArrayDark[i] - TNArrayUntyped[i],
                name=f"Commit to typing T{i} as D",
                integer_only=True,
            )
        )
        all_recipes.append(
            Recipe(
                expression=TNBeltLight[i] * LUMINANCE_BELTS_PER_ARRAY - TNArrayLight[i],
                name=f"Add belt capacity to L-Array T{i}",
                integer_only=True,
            )
        )
        all_recipes.append(
            Recipe(
                expression=TNBeltDark[i] * LUMINANCE_BELTS_PER_ARRAY - TNArrayDark[i],
                name=f"Add belt capacity to T-Array T{i}",
                integer_only=True,
            )
        )
    for i in range(2, 5, 2):
        all_recipes.append(
            Recipe(
                expression=TNArrayEq[i] - TNArrayUntyped[i],
                name=f"Commit to typing T{i} as E",
                integer_only=True,
            )
        )
        all_recipes.append(
            Recipe(
                expression=TNBeltEq[i] * LUMINANCE_BELTS_PER_ARRAY - TNArrayEq[i],
                name=f"Add belt capacity to E-Array T{i}",
                integer_only=True,
            )
        )

    def std_building(building_name, power):
        def make_recipe(
            inputs,
            outputs,
            /,
            max_multiples=inf,
            integer_only=False,
            integer_inputs=None,
        ):
            power_str = f" ({power} W)" if power else ""
            name = f"{building_name}{power_str}: {inputs} --> {outputs}"
            additional_tags = "" if integer_inputs else HIDDEN
            counter = std_alloc(name, additional_tags=additional_tags)
            counter_inputs = power * Watt
            if integer_inputs:
                counter_inputs = counter_inputs + integer_inputs
            all_recipes.append(
                Recipe(
                    -counter_inputs + counter,
                    name=f"Assign Allocation: {name}",
                    integer_only=True,
                )
            )
            all_recipes.append(
                Recipe(
                    -counter - inputs + outputs,
                    name=name,
                    max_multiples=max_multiples,
                    integer_only=integer_only,
                )
            )

        return make_recipe

    for metatransfer_option in [  # non-exhaustive list
        1500 / 60 * OriginiumOre,
        1500 / 60 * AmethystOre,
        1500 / 60 * DenseOriginiumPowder,
        1500 / 60 * FerriumOre,
        1500 / 60 / 2 * Steel,
        1500 / 60 / 50 * HCValleyBattery,
        1500 / 60 / 20 * SCValleyBattery,
        1500 / 60 / 20 * LCValleyBattery,
    ]:
        all_recipes.append(
            Recipe(
                -MetatransferAllocation + metatransfer_option,
                f"Choose Metatransfer: {metatransfer_option}",
                integer_only=True,
            )
        )
    std_pump = std_building("Fluid Pump", 10)
    std_pump(0, 60 * Water)
    std_pump2 = std_building("Acid Resistant Pump Mk II", 20)
    std_pump2(0, 60 * Acid)
    std_refine = std_building("Refining Unit", 5)
    std_refine(30 * CupriumOre + 30 * Water, 30 * Cuprium + 30 * Sewage)
    std_refine(30 * FerriumOre, 30 * Ferrium)
    std_refine(30 * FerriumPowder, 30 * Ferrium)
    std_refine(30 * AmethystOre, 30 * Amethyst)
    std_refine(30 * OriginiumOre, 30 * Origocrust)
    std_refine(30 * DenseOrigocrustPowder, 30 * PackedOrigocrust)
    std_refine(30 * DenseFerriumPowder, 30 * Steel)
    std_refine(30 * CrystonPowder, 30 * CrystonFiber)
    std_refine(30 * DenseCarbonPowder, 30 * StabilizedCarbon)
    std_refine(30 * DenseOriginiumPowder, 30 * DenseOrigocrustPowder)
    std_refine(30 * Buckflower, 30 * Carbon)
    std_refine(30 * Sandleaf, 30 * Carbon)
    if args.enable_jincao:
        std_refine(30 * Jincao, 60 * Carbon)
    std_refine(30 * Yazhen, 60 * Carbon)
    if args.event == CHUBBY_LUNG_EVENT:
        std_refine(30 * Xiranite, 30 * ProtoXiranite)
        std_refine(6 * HeavyXiranite, 6 * ProtoHeavyXiranite)
    std_shred = std_building("Shredding Unit", 5)
    std_shred(30 * Cuprium, 30 * CupriumPowder)
    std_shred(30 * Ferrium, 30 * FerriumPowder)
    std_shred(30 * Amethyst, 30 * AmethystPowder)
    std_shred(30 * OriginiumOre, 30 * OriginiumPowder)
    std_shred(30 * Carbon, 60 * CarbonPowder)
    std_shred(30 * Origocrust, 30 * OrigocrustPowder)
    std_shred(30 * Buckflower, 60 * BuckflowerPowder)
    std_shred(30 * Citrome, 60 * CitromePowder)
    std_shred(30 * Sandleaf, 90 * SandleafPowder)
    std_shred(30 * Aketine, 60 * AketinePowder)
    std_shred(30 * Jincao, 60 * JincaoPowder)
    std_shred(30 * Yazhen, 60 * YazhenPowder)
    std_fit = std_building("Fitting Unit", 20)
    std_fit(30 * Ferrium, 30 * FerriumPart)
    std_fit(30 * Amethyst, 30 * AmethystPart)
    std_fit(30 * Steel, 30 * SteelPart)
    std_fit(30 * CrystonFiber, 30 * CrystonPart)
    std_fit(30 * Cuprium, 30 * CupriumPart)
    std_fit(30 * Hetonite, 6 * HetonitePart)
    std_fit(30 * Pyrrolite, 6 * PyrrolitePart)
    std_fit(30 * LCuprium, 30 * LCupriumPart)
    std_fit(30 * TCuprium, 30 * TCupriumPart)
    std_fit(30 * Lucidolite, 30 * LucidolitePart)
    if args.event == CHUBBY_LUNG_EVENT:
        std_refine(30 * ProtoXiranCuprium, 6 * ProtoXiranCupriumPart)
    std_mould = std_building("Moulding Unit", 10)
    std_mould(60 * Cuprium + 30 * Inergen, 30 * CupriumCanister)
    std_mould(60 * Ferrium, 30 * FerriumBottle)
    std_mould(60 * Amethyst, 30 * AmethystBottle)
    std_mould(60 * Steel, 30 * SteelBottle)
    std_mould(60 * CrystonFiber, 30 * CrystonBottle)
    std_mould(60 * Cuprium, 30 * CupriumBottle)
    std_mould(60 * Hetonite, 30 * HetoniteBottle)
    if args.event == CHUBBY_LUNG_EVENT:
        std_mould(30 * ProtoXiranite, 30 * ProtoChubbyLungShell)
        std_mould(6 * ProtoHeavyXiranite + 30 * Inergen, 6 * ProtoChubbyLungHeavyShell)
    std_plant = std_building("Planting Unit", 20)
    std_plant(30 * JincaoSeed + 30 * Water, 60 * Jincao)
    std_plant(30 * YazhenSeed + 30 * Water, 60 * Yazhen)
    std_plant(30 * BuckflowerSeed, 30 * Buckflower)
    std_plant(30 * CitromeSeed, 30 * Citrome)
    std_plant(30 * SandleafSeed, 30 * Sandleaf)
    std_plant(30 * AketineSeed, 30 * Aketine)
    std_seedpick = std_building("Seed-Picking Unit", 10)
    std_seedpick(30 * Buckflower, 60 * BuckflowerSeed)
    std_seedpick(30 * Citrome, 60 * CitromeSeed)
    std_seedpick(30 * Sandleaf, 60 * SandleafSeed)
    std_seedpick(30 * Aketine, 60 * AketineSeed)
    std_seedpick(30 * Jincao, 30 * JincaoSeed)
    std_seedpick(30 * Yazhen, 30 * YazhenSeed)
    std_treatment = std_building("Water Treatment Unit", 50)
    std_treatment(30 * Sewage, 0)
    std_treatment(30 * XirconEffluent, 0)
    std_treatment(30 * InertXirconEffluent, 0)
    std_gear = std_building("Gearing Unit", 10)
    std_gear(30 * Origocrust + 30 * Amethyst, 6 * AmethystComponent)
    std_gear(60 * Origocrust + 60 * Ferrium, 6 * FerriumComponent)
    std_gear(60 * PackedOrigocrust + 60 * CrystonFiber, 6 * CrystonComponent)
    std_gear(60 * PackedOrigocrust + 60 * Xiranite, 6 * XiraniteComponent)
    std_gear(60 * CupriumPart + 60 * Xiranite, 6 * CupriumComponent)
    std_gear(12 * HetonitePart + 12 * HeavyXiranite, 6 * HetoniteComponent)
    std_gear(6 * PyrrolitePart + 12 * HeavyXiranite, 6 * PyrroliteComponent)
    std_fill = std_building("Filling Unit", 20)
    std_fill(
        30 * CupriumBottle + 30 * YazhenSolution,
        30 * CupriumBottlefilledwithYazhenSolution,
    )
    std_fill(
        30 * CupriumBottle + 30 * JincaoSolution,
        30 * CupriumBottlefilledwithJincaoSolution,
    )
    std_fill(
        30 * FerriumBottle + 30 * YazhenSolution,
        30 * FerriumBottlefilledwithYazhenSolution,
    )
    std_fill(
        30 * FerriumBottle + 30 * JincaoSolution,
        30 * FerriumBottlefilledwithJincaoSolution,
    )
    std_pack = std_building("Packaging Unit", 20)
    std_pack(30 * AmethystPart + 6 * AketinePowder, 6 * IndustrialExplosive)
    std_pack(30 * AmethystPart + 60 * OriginiumPowder, 6 * LCValleyBattery)
    std_pack(60 * FerriumPart + 90 * OriginiumPowder, 6 * SCValleyBattery)
    std_pack(60 * SteelPart + 90 * DenseOriginiumPowder, 6 * HCValleyBattery)
    std_pack(
        60 * FerriumPart + 30 * FerriumBottlefilledwithYazhenSolution,
        6 * YazhenSyringeC,
    )
    std_pack(
        60 * FerriumPart + 30 * FerriumBottlefilledwithJincaoSolution, 6 * JincaoDrink
    )
    std_pack(
        60 * CupriumPart + 30 * CupriumBottlefilledwithYazhenSolution,
        6 * YazhenSyringeA,
    )
    std_pack(
        60 * CupriumPart + 30 * CupriumBottlefilledwithJincaoSolution, 6 * JincaoTea
    )
    std_pack(30 * Xiranite + 90 * DenseOriginiumPowder, 6 * LCWulingBattery)
    std_pack(30 * Xircon + 120 * DenseOriginiumPowder, 6 * SCWulingBattery)
    std_pack(30 * CupriumCanister + 30 * Xiranite, 60 * SeparatorCore)
    std_pack(60 * LCupriumPart + 30 * Luminarite, 30 * CuPKGLuminariteComponent)
    std_pack(90 * TCupriumPart + 12 * HeavyXiranite, 30 * CuPKGHeavyIC)
    std_pack(
        30 * LucidolitePart + 30 * DenseOriginiumPowder, 30 * LucidoliteEnergyBrick
    )
    std_pack(30 * Equiranite + 120 * DenseOriginiumPowder, 6 * HCWulingBattery)
    if args.event == CHUBBY_LUNG_EVENT:
        std_pack(120 * CupriumPart + 30 * Xiranite, 30 * ProtoCupriumFrame)
        std_pack(
            30 * ProtoChubbyLungShell + 30 * ProtoCupriumFrame, 6 * XiraniteChubbyLung
        )
        std_pack(
            6 * ProtoXiranCupriumPart + 6 * HeavyXiranite, 6 * ProtoXiranCupriumFrame
        )
        std_pack(
            6 * ProtoChubbyLungHeavyShell + 6 * ProtoXiranCupriumFrame,
            6 * HeavyXiraniteChubbyLung,
        )
    std_grind = std_building("Grinding Unit", 50)
    std_grind(60 * FerriumPowder + 30 * SandleafPowder, 30 * DenseFerriumPowder)
    std_grind(60 * AmethystPowder + 30 * SandleafPowder, 30 * CrystonPowder)
    std_grind(60 * OriginiumPowder + 30 * SandleafPowder, 30 * DenseOriginiumPowder)
    std_grind(60 * CarbonPowder + 30 * SandleafPowder, 30 * DenseCarbonPowder)
    std_grind(60 * OrigocrustPowder + 30 * SandleafPowder, 30 * DenseOrigocrustPowder)
    std_grind(60 * BuckflowerPowder + 30 * SandleafPowder, 30 * GroundBuckflowerPowder)
    std_grind(60 * CitromePowder + 30 * SandleafPowder, 30 * GroundCitromePowder)
    std_reactor = std_building("Reactor Crucible", 50)
    std_reactor(30 * JincaoPowder + 30 * Water, 30 * JincaoSolution)
    std_reactor(30 * YazhenPowder + 30 * Water, 30 * YazhenSolution)
    std_reactor(30 * Xiranite + 30 * Water, 30 * LiquidXiranite)
    std_reactor(30 * HeavyXiranite + 30 * Acid, 30 * LiquidHeavyXiranite)
    std_reactor(30 * CupriumPowder + 30 * Acid, 30 * CupriumSolution)
    std_reactor(
        30 * LiquidXiranite + 30 * Sewage,
        30 * XirconEffluent + 30 * InertXirconEffluent,
    )
    std_reactor(60 * XirconEffluent + 30 * FerriumPowder, 30 * Xircon + 30 * Sewage)
    std_reactor(60 * HetoniteSolution + 30 * FerriumPowder, 30 * Hetonite + 30 * Sewage)
    std_forge = std_building("Forge of the Sky", 50)
    std_forge(
        60 * StabilizedCarbon + 30 * Water,
        30 * Xiranite,
        integer_inputs=ForgeAllocation,
    )
    std_forge(
        60 * Xiranite + 30 * XirconEffluent,
        6 * HeavyXiranite,
        integer_inputs=ForgeAllocation,
    )
    std_forge(
        30 * Carbon + 30 * Water,
        30 * Xiranite,
        integer_inputs=ForgeAllocation + StableENV,
    )
    std_purify = std_building("Purification Unit", 50)
    std_purify(60 * Xiragen + 60 * SeparatorCore, 30 * HeavyXiragen)
    std_purify(
        60 * Xiragen + 30 * SeparatorCore, 30 * HeavyXiragen, integer_inputs=StableENV
    )
    std_purify(60 * CupriumGas + 60 * SeparatorCore, 30 * HetoniteGas)
    std_purify(
        60 * CupriumGas + 30 * SeparatorCore, 30 * HetoniteGas, integer_inputs=StableENV
    )
    std_purify(120 * InertXirconEffluent, 30 * XirconEffluent + 30 * Water)
    std_purify(120 * CupriumSolution, 30 * HetoniteSolution + 30 * Acid)
    std_purify(60 * TurbidLucidoliteGas + 60 * SeparatorCore, 60 * CleanLucidoliteGas)
    std_forge_of_eq = std_building("Forge of Equilibrium", 50)
    std_forge_of_eq(60 * Equiranite + 60 * Equiprium, 30 * Lucidolite)
    std_forge_of_eq(30 * Luminarite + 30 * Turbidarite, 12 * HeavyXiranite)
    std_forge_of_eq(60 * LCuprium + 60 * TCuprium, 30 * Hetonite)
    std_lg_transmute = std_building("Fluid-Gas Transmuting Unit", 50)

    def std_lg_transmute_pair(lside, gside):
        std_lg_transmute(lside, gside, integer_inputs=6 * LiquidXiranite)
        std_lg_transmute(gside, lside, integer_inputs=6 * LiquidXiranite)

    std_lg_transmute_pair(30 * Water, 30 * Aquagen)
    std_lg_transmute_pair(30 * Acid, 30 * Acridgen)
    std_lg_transmute_pair(30 * LiquidXiranite, 30 * Xiragen)
    std_lg_transmute_pair(12 * LiquidHeavyXiranite, 30 * HeavyXiragen)
    std_lg_transmute_pair(60 * CupriumSolution, 30 * CupriumGas)
    std_lg_transmute_pair(30 * HetoniteSolution, 30 * HetoniteGas)
    std_sg_transmute = std_building("Solid-Gas Transmuting Unit", 50)

    def std_sg_transmute_pair(sside, gside):
        std_sg_transmute(sside, gside, integer_inputs=6 * Xiragen)
        std_sg_transmute(gside, sside, integer_inputs=6 * Xiragen)

    std_sg_transmute_pair(30 * Xiranite, 30 * Xiragen)
    std_sg_transmute_pair(12 * HeavyXiranite, 30 * HeavyXiragen)
    std_sg_transmute_pair(60 * Cuprium, 30 * CupriumGas)
    std_sg_transmute_pair(30 * Hetonite, 60 * HetoniteGas)
    std_sg_transmute_pair(30 * Pyrrolite, 30 * PyrroliteGas)
    std_sg_transmute_pair(60 * Lucidolite, 60 * CleanLucidoliteGas)
    std_sg_transmute_pair(60 * Equiprium, 30 * EquipriumGas)
    std_sg_transmute_pair(60 * Equiranite, 30 * Equiragen)
    if args.event == CHUBBY_LUNG_EVENT:
        std_sg_transmute_pair(30 * ProtoXiranCuprium, 30 * ProtoXiranCupriumGas)
    std_gas_reactor = std_building("Gas Reactor Globe", 50)
    std_gas_reactor(
        60 * HetoniteGas + 30 * Xiragen, 30 * PyrroliteGas, integer_inputs=AcridENV
    )
    std_gas_reactor(
        30 * EquipriumGas + 30 * Equiragen,
        30 * CleanLucidoliteGas + 30 * TurbidLucidoliteGas,
    )
    if args.event == CHUBBY_LUNG_EVENT:
        std_gas_reactor(
            60 * CupriumGas + 30 * Xiragen,
            30 * ProtoXiranCupriumGas,
            integer_inputs=StableENV,
        )
    std_field = std_building(
        "Gas Dispersing Unit", 0.01
    )  # real cost is 0, but we don't want LP to treat it as free
    std_field(6 * Inergen, 4 * StableENV, integer_only=True)
    std_field(6 * Aquagen, 4 * HumidENV, integer_only=True)
    std_field(6 * Acridgen, 4 * AcridENV, integer_only=True)
    std_field(6 * Xiragen, 4 * XiraniteENV, integer_only=True)
    std_thermal = std_building("Thermal Bank", 0)
    std_thermal(7.5 * OriginiumOre, 50 * Watt)
    std_thermal(1.5 * LCValleyBattery, 220 * Watt)
    std_thermal(1.5 * SCValleyBattery, 420 * Watt)
    std_thermal(1.5 * HCValleyBattery, 1100 * Watt)
    std_thermal(1.5 * LCWulingBattery, 1600 * Watt)
    std_thermal(1.5 * SCWulingBattery, 3200 * Watt)
    std_thermal(1.5 * HCWulingBattery, 6400 * Watt)

    if args.allow_forge_of_luminance:
        std_luminance = std_building("Forge of Luminance", 0)
        std_luminance_bipolar = std_building(
            "Bipolar Forge of Luminance diagonal formation", 0
        )
        std_luminance_both = std_building(
            "Bipolar/normal Forge of Luminance diagonal formation", 0
        )
        std_luminance(6 * Xiragen, SingleArray, integer_only=True)
        # Optimized stacking in diagonal shape
        for i in range(1, 4):
            std_luminance_bipolar(
                2 * i * 6 * Xiragen,
                TNArrayUntyped[2] * 2 + (i - 1) * TNArrayUntyped[4],
                integer_only=True,
            )
            std_luminance_both(
                (2 * i + 2) * 6 * Xiragen,
                TNArrayUntyped[2] + i * TNArrayUntyped[4],
                integer_only=True,
            )
            std_luminance_both(
                (2 * i + 4) * 6 * Xiragen,
                (i + 1) * TNArrayUntyped[4],
                integer_only=True,
            )
        # Illuminate Xiranite/Cuprium
        for i in range(5):
            if TNArrayLight[i] is not None:
                std_light = std_building(f"T{i} L-Array", 0)
                std_light(
                    30 * Xiranite,
                    30 * Xiranite
                    + 30 * array_efficiency_light_dark[i] * (Luminarite - Xiranite),
                    integer_inputs=TNBeltLight[i],
                )
                std_light(
                    30 * Cuprium,
                    30 * Cuprium
                    + 30 * array_efficiency_light_dark[i] * (LCuprium - Cuprium),
                    integer_inputs=TNBeltLight[i],
                )
            if TNArrayDark[i] is not None:
                std_dark = std_building(f"T{i} T-Array", 0)
                std_dark(
                    30 * Xiranite,
                    30 * Xiranite
                    + 30 * array_efficiency_light_dark[i] * (Turbidarite - Xiranite),
                    integer_inputs=TNBeltDark[i],
                )
                std_dark(
                    30 * Cuprium,
                    30 * Cuprium
                    + 30 * array_efficiency_light_dark[i] * (TCuprium - Cuprium),
                    integer_inputs=TNBeltDark[i],
                )
            if TNArrayEq[i] is not None:
                std_eq = std_building(f"T{i} E-Array", 0)
                std_eq(
                    30 * Xiranite,
                    30 * Xiranite
                    + 30 * array_efficiency_eq[i] * (Equiranite - Xiranite),
                    integer_inputs=TNBeltEq[i],
                )
                std_eq(
                    30 * Cuprium,
                    30 * Cuprium + 30 * array_efficiency_eq[i] * (Equiprium - Cuprium),
                    integer_inputs=TNBeltEq[i],
                )

    std_sell = std_building("Sell", 0)
    if args.enable_sellable_diversity_penalty:
        std_sell_part = std_sell
        max_monotype_before_penalty = args.dollar_goal * 0.45

        def std_sell(sellable, sell_value):
            base_price_wsb = sell_value.count(WulingStockBill)
            std_sell_part(
                sellable,
                sell_value,
                max_multiples=max_monotype_before_penalty / base_price_wsb,
            )
            # Multiple penalty bands
            for i in range(1, 20):
                penalty_mul = 0.8**i
                penalty_sell_value = sell_value * penalty_mul
                penalty_sell_wsb = base_price_wsb * penalty_mul
                penalty_max_earned = args.dollar_goal * 0.1
                std_sell_part(
                    sellable,
                    penalty_sell_value,
                    max_multiples=penalty_max_earned / penalty_sell_wsb,
                )

    std_sell(Xiranite, WulingStockBill)
    std_sell(CupriumPart, WulingStockBill)
    std_sell(SeparatorCore, WulingStockBill)
    std_sell(YazhenSyringeC, 16 * WulingStockBill)
    if args.enable_jincao:
        std_sell(JincaoDrink, 16 * WulingStockBill)
    std_sell(YazhenSyringeA, 22 * WulingStockBill)
    if args.enable_jincao:
        std_sell(JincaoTea, 22 * WulingStockBill)
    std_sell(LCWulingBattery, 25 * WulingStockBill)
    std_sell(HeavyXiranite, 27 * WulingStockBill)
    std_sell(HetonitePart, 48 * WulingStockBill)
    std_sell(SCWulingBattery, 54 * WulingStockBill)
    std_sell(PyrrolitePart, 70 * WulingStockBill)
    if args.event == CHUBBY_LUNG_EVENT:
        std_sell(XiraniteChubbyLung, 100 * WulingStockBill + 10 * BlueCert)
        std_sell(HeavyXiraniteChubbyLung, 200 * WulingStockBill + 20 * BlueCert)
    std_test_area = std_building("Test Area Purification Node", 0)
    std_test_area(
        30 * Sewage, XirconEffluent, max_multiples=args.test_area_max_multiples
    )
    if args.target == "mixed":
        goal_material = PerformancePoint = Material(name="pp", tags=VIRTUAL + HIDDEN)

        def pp_satisfaction(target_mat, mat_amount, pp_worth):
            target_expr = mat_amount * target_mat
            First100Percent = std_alloc(
                f"First 100% of {target_expr}", additional_tags=HIDDEN
            )
            std_pt = std_building(f"Award Points For {target_mat}", 0)
            std_pt(target_expr, First100Percent, max_multiples=1)
            std_pt(First100Percent, pp_worth * 0.1 * PerformancePoint)
            std_pt(
                First100Percent, pp_worth * 0.8 * PerformancePoint, integer_only=True
            )
            # N segments with same output but different input
            # smallest input one is the best and will be taken first
            N_SEGMENTS = 30
            R = 0.85
            for i in range(N_SEGMENTS):
                std_pt(
                    mat_amount * R**i * target_mat,
                    pp_worth * 0.2 / N_SEGMENTS * PerformancePoint,
                    max_multiples=1,
                )

        pp_satisfaction(WulingStockBill, args.dollar_goal, 10000)
        if args.blue_cert_goal:
            pp_satisfaction(BlueCert, args.blue_cert_goal, 10000)
        # since the factory already covers its own power cost, the power
        # goal is only for additional buildings
        pp_satisfaction(Watt, args.power_goal, 10000)

        def pp_nonzero(target_mat, mat_amount, pp_worth):
            std_pt = std_building(f"Award Points For {target_mat}", 0)
            # N segments with same output but different input
            # smallest input one is the best and will be taken first
            N_SEGMENTS = 100
            R = 1.1
            in_amounts = [R**i for i in range(N_SEGMENTS)]
            mul = mat_amount / sum(in_amounts[: N_SEGMENTS // 2])
            for i in range(N_SEGMENTS):
                std_pt(
                    mul * in_amounts[i] * target_mat,
                    pp_worth / N_SEGMENTS * PerformancePoint,
                    max_multiples=1,
                )

        def pp_limit(target_mat, mat_limit_amount, pp_worth):
            std_pt = std_building(f"Award Points For {target_mat}", 0)
            # N segments with same output but different input
            # smallest input one is the best and will be taken first
            N_SEGMENTS = 50
            R = 1.1
            in_amounts = [R**i for i in range(N_SEGMENTS)]
            mul = mat_limit_amount / sum(in_amounts)
            for i in range(N_SEGMENTS):
                std_pt(
                    mul * in_amounts[i] * target_mat,
                    pp_worth / N_SEGMENTS * PerformancePoint,
                    max_multiples=1,
                )

        def pp_nonzero_with_limit(
            target_mat, mat_normal_amount, mat_limit_amount, pp_worth
        ):
            pp_limit(target_mat, mat_normal_amount, pp_worth * 0.8)
            pp_limit(target_mat, mat_limit_amount - mat_normal_amount, pp_worth * 0.2)

        CraftingPoint = []
        for i in range(4):
            CraftingPoint.append(
                Material(name=f"Wuling Tier {i + 1} Gear", unit=PMIN, tags=VIRTUAL)
            )
        std_craft = std_building("Gear Crafting", 0)
        std_craft(50 * XiraniteComponent, CraftingPoint[0])
        std_craft(50 * CupriumComponent, CraftingPoint[1])
        std_craft(50 * HetoniteComponent, CraftingPoint[2])
        std_craft(50 * PyrroliteComponent, CraftingPoint[3])
        std_craft(CraftingPoint[1], CraftingPoint[0])
        std_craft(CraftingPoint[2], 5 * CraftingPoint[1])
        std_craft(CraftingPoint[3], 2 * CraftingPoint[2])
        pp_nonzero(CraftingPoint[0], 0.05, 100)
        pp_nonzero(CraftingPoint[1], 0.05, 100)
        pp_nonzero(CraftingPoint[2], 0.05, 100)
        pp_nonzero(CraftingPoint[3], 0.1, 200)
        # materials that already occur in other pipelines can be siphoned to
        # a stash in storage mode, or for liquids, a fluid tank. After
        # quickly saving up the small amount, it will not siphon anymore
        # from main production
        # pp_nonzero(CupriumCanister, 1, 200)
        # pp_nonzero(CupriumPart, 0.5, 100)
        pp_nonzero(HetonitePart, 0.5, 100)
        pp_nonzero(PyrrolitePart, 1, 500)
        # pp_nonzero(LiquidXiranite, 15, 200)
        # pp_nonzero(LiquidHeavyXiranite, 0.5, 100)
        # no need to model delivery jobs
        # 14000/day * 2 ~= 19.4/min
        # this is easily met with the excess of sellable goods (which we
        # can't sell anyway), or some unused starting solids, or with a
        # single planting loop (30/min), or sandleaf + sandleaf powder +
        # carbon + carbon powder gives you 4 different solids
        if args.nwez_rebuilding_goals != "off":
            std_rebuild = std_building(
                "North Wuling EZ Rebuilding: Deliver to Depot", 0
            )
            RebuildingPoint = Material(
                name="North Wuling EZ Rebuilding Point", unit=PMIN, tags=VIRTUAL
            )
            std_rebuild(
                30 * CuPKGLuminariteComponent
                + 30 * CuPKGHeavyIC
                + 60 * LucidoliteEnergyBrick,
                20 * RebuildingPoint,
            )
            if args.nwez_rebuilding_goals == "max":
                std_rebuild(RebuildingPoint, 1000 * PerformancePoint, max_multiples=20)
            else:
                pp_nonzero_with_limit(RebuildingPoint, 15, 20, 200)
    optimize(
        set(),
        all_recipes,
        goal_material,
        force_fractions=args.force_fractions,
        graph_outfile=args.graph_outfile,
    )
