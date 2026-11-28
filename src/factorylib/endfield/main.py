import argparse

from numpy import inf

from factorylib.diagram import build_graph, render_graph
from factorylib.fractions import snap_multiples
from factorylib.material import GAS, HIDDEN, LIQUID, SOLID, VIRTUAL, Material, Recipe
from factorylib.optimize import solve
from factorylib.report import print_report

NO_EVENT = "none"
CHUBBY_LUNG_EVENT = "chubby-lung"
GAME_1P4 = "1.4"
GAME_1P7 = "1.7"

# 1.7 "old dam area" resource nodes, added on top of the 1.4 supply defaults
# (5x10 + 5x20 Xiragen, 3x10 + 1x20 Cuprium Ore, items/min).
_1P7_EXTRA_XIRAGEN = 5 * 10 + 5 * 20
_1P7_EXTRA_CUPRIUM_ORE = 3 * 10 + 1 * 20
_DEFAULT_FORGES = {GAME_1P4: 12, GAME_1P7: 16}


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
        default=None,
        help=(
            "Cuprium Ore supply, in items/min (default 420; 470 for "
            "--game-version 1.7, which adds the old dam area's nodes)"
        ),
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
        default=None,
        help=(
            "Xiragen supply, in items/min (default 100; 250 for "
            "--game-version 1.7, which adds the old dam area's nodes)"
        ),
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
        default=None,
        help=(
            "Number of Forge of the Sky buildings, split (as an integer "
            "choice) between its competing recipes (default 12; 16 for "
            "--game-version 1.7)."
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
        "-V",
        "--game-version",
        choices=[GAME_1P4, GAME_1P7],
        default=GAME_1P4,
        help=(
            "Which game version's economy to model. 1.7 raises the default "
            "Xiragen/Cuprium Ore supply and Forge of the Sky limit, and adds "
            "the Forge of Luminance arrays, Forge of Equilibrium, Lucidolite "
            "chain and HC Wuling Battery."
        ),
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
    args = parser.parse_args()
    is_1p7 = args.game_version == GAME_1P7
    if args.cuprium_ore is None:
        args.cuprium_ore = 420.0 + (_1P7_EXTRA_CUPRIUM_ORE if is_1p7 else 0)
    if args.xiragen is None:
        args.xiragen = 100.0 + (_1P7_EXTRA_XIRAGEN if is_1p7 else 0)
    if args.max_forges is None:
        args.max_forges = _DEFAULT_FORGES[args.game_version]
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

    StableENV = Material(name="Stable ENV", tags=VIRTUAL)
    HumidENV = Material(name="Humid ENV", tags=VIRTUAL)
    AcridENV = Material(name="Acrid ENV", tags=VIRTUAL)
    XiraniteENV = Material(name="Xiranite ENV", tags=VIRTUAL)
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
    if args.event == CHUBBY_LUNG_EVENT:
        std_sg_transmute_pair(30 * ProtoXiranCuprium, 30 * ProtoXiranCupriumGas)
    std_gas_reactor = std_building("Gas Reactor Globe", 50)
    std_gas_reactor(
        60 * HetoniteGas + 30 * Xiragen, 30 * PyrroliteGas, integer_inputs=AcridENV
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
    std_sell = std_building("Sell", 0)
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
    if is_1p7:
        # Forge of Luminance arrays. Layout compromise (issue #21): each
        # field has 2 belts passing through it, 5 cells each, so every item
        # gets exactly one transmute chance and one activation (6 Xiragen/min
        # per forge) buys 2 belts = 60 items/min of throughput. Capacity is
        # the expected converted items/min = 60 * chance. Stacked fields give
        # 20/40/60/100%: 1 forge = 12/min, 4-stack = 60/min (15 per forge),
        # E-Array (1L+1T, 40%) = 24/min per pair. Unconverted items are
        # assumed filtered and recirculated; space beyond that isn't penalized.
        LArray = Material(name="L-Array Capacity", unit=PMIN, tags=VIRTUAL)
        TArray = Material(name="T-Array Capacity", unit=PMIN, tags=VIRTUAL)
        EArray = Material(name="E-Array Capacity", unit=PMIN, tags=VIRTUAL)
        Luminarite = std_solid("Luminarite")
        Turbidarite = std_solid("Turbidarite")
        Equiranite = std_solid("Equiranite")
        LCuprium = std_solid("L-Cuprium")
        TCuprium = std_solid("T-Cuprium")
        Equiprium = std_solid("Equiprium")
        LCupriumPart = std_solid("L-Cuprium Part")
        TCupriumPart = std_solid("T-Cuprium Part")
        Lucidolite = std_solid("Lucidolite")
        LucidolitePart = std_solid("Lucidolite Part")
        CuPKGLuminariteComponent = std_solid("CuPKG Luminarite Component")
        CuPKGHeavyIC = std_solid("CuPKG Heavy IC")
        LucidoliteEnergyBrick = std_solid("Lucidolite Energy Brick")
        HCWulingBattery = std_solid("HC Wuling Battery")
        CleanLucidoliteGas = std_gas("Clean Lucidolite Gas")
        TurbidLucidoliteGas = std_gas("Turbid Lucidolite Gas")
        EquipriumGas = std_gas("Equiprium Gas")
        Equiragen = std_gas("Equiragen")
        std_luminance = std_building("Forge of Luminance", 0)
        std_luminance(6 * Xiragen, 12 * LArray, integer_only=True)
        std_luminance(24 * Xiragen, 60 * LArray, integer_only=True)
        std_luminance(6 * Xiragen, 12 * TArray, integer_only=True)
        std_luminance(24 * Xiragen, 60 * TArray, integer_only=True)
        std_luminance(12 * Xiragen, 24 * EArray, integer_only=True)
        std_convert = std_building("Array Conversion", 0)
        std_convert(30 * Xiranite + 30 * LArray, 30 * Luminarite)
        std_convert(30 * Cuprium + 30 * LArray, 30 * LCuprium)
        std_convert(30 * Xiranite + 30 * TArray, 30 * Turbidarite)
        std_convert(30 * Cuprium + 30 * TArray, 30 * TCuprium)
        std_convert(30 * Xiranite + 30 * EArray, 30 * Equiranite)
        std_convert(30 * Cuprium + 30 * EArray, 30 * Equiprium)
        std_fit(30 * LCuprium, 30 * LCupriumPart)
        std_fit(30 * TCuprium, 30 * TCupriumPart)
        std_fit(30 * Lucidolite, 30 * LucidolitePart)
        std_pack(60 * LCupriumPart + 30 * Luminarite, 30 * CuPKGLuminariteComponent)
        std_pack(90 * TCupriumPart + 12 * HeavyXiranite, 30 * CuPKGHeavyIC)
        std_pack(
            30 * LucidolitePart + 30 * DenseOriginiumPowder, 30 * LucidoliteEnergyBrick
        )
        std_pack(30 * Equiranite + 120 * DenseOriginiumPowder, 6 * HCWulingBattery)
        std_equilibrium = std_building("Forge of Equilibrium", 50)
        std_equilibrium(60 * Equiranite + 60 * Equiprium, 30 * Lucidolite)
        std_equilibrium(30 * Luminarite + 30 * Turbidarite, 12 * HeavyXiranite)
        std_equilibrium(60 * LCuprium + 60 * TCuprium, 30 * Hetonite)
        std_sg_transmute_pair(60 * Lucidolite, 60 * CleanLucidoliteGas)
        std_sg_transmute_pair(60 * Equiprium, 30 * EquipriumGas)
        std_sg_transmute_pair(60 * Equiranite, 30 * Equiragen)
        std_purify(
            60 * TurbidLucidoliteGas + 60 * SeparatorCore, 60 * CleanLucidoliteGas
        )
        # 50/50 roll between clean and turbid output, modeled as its average
        std_gas_reactor(
            30 * EquipriumGas + 30 * Equiragen,
            30 * CleanLucidoliteGas + 30 * TurbidLucidoliteGas,
        )
        std_thermal(1.5 * HCWulingBattery, 6400 * Watt)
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
        if is_1p7:
            # 1.7 delivery quotas: a normal amount is 40k/day each
            for quota_material in (
                CuPKGLuminariteComponent,
                CuPKGHeavyIC,
                LucidoliteEnergyBrick,
            ):
                pp_nonzero(quota_material, 40000 / 1440, 100)
        # pp_nonzero(LiquidXiranite, 15, 200)
        # pp_nonzero(LiquidHeavyXiranite, 0.5, 100)
        # no need to model delivery jobs
        # 14000/day * 2 ~= 19.4/min
        # this is easily met with the excess of sellable goods (which we
        # can't sell anyway), or some unused starting solids, or with a
        # single planting loop (30/min), or sandleaf + sandleaf powder +
        # carbon + carbon powder gives you 4 different solids
    optimize(
        set(),
        all_recipes,
        goal_material,
        force_fractions=args.force_fractions,
        graph_outfile=args.graph_outfile,
    )
