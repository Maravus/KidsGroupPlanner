import pandas as pd
import numpy as np
import logging
import typer

from pathlib import Path
from typing import Annotated

class NancysKidsPlanner:
    def __init__(self, csv_file_path: Path, threshold: int = None):
        self.df = pd.read_csv(csv_file_path)
        logging.debug(self.df)

        self.opts = self._create_opts_list()
        self.dct = self._create_dct(threshold)

        self.total_possible_solutions = self._calculate_solution_space()
        self.total_solutions = 0

    def _create_dct(self, threshold: int):
        kids = len(self.df)
        available_options = len(self.df.columns) - 1
        avg = int(kids / available_options)
        groups_with_diff_1 = kids % available_options
        min_diff = int(groups_with_diff_1 != 0)

        if threshold is None:
            threshold = min_diff
        else:
            # Set threshold only if no solution has been found!
            threshold = threshold

        dct = {
            "kids": kids,
            "available_options": available_options,
            "cut_threshold": max(min_diff, threshold),
            "groups_with_diff_1": groups_with_diff_1,
            "diff_list": [-avg for i in range(0, available_options)],
            "list": [],
        }
        logging.info(dct)
        return dct

    def _create_opts_list(self):
        opts = []
        for index, row in self.df.iterrows():
            opt_list = []
            for col, opt in enumerate(row):
                if col != 0 and opt is not np.nan:
                    # [opt_x, ..., opt_n]
                    opt_list.append(col)
            if len(opt_list) == 0:
                logging.error(f"{row.iloc[0]} has no options selected! Every kid needs at least 1 option! Aborting...")
                exit(1)
            opts.append(opt_list)
            logging.debug(f"{row.iloc[0]} - Options: {opt_list}")
        return opts

    def _cut(self):
        if max(self.dct["diff_list"]) > self.dct["cut_threshold"] :
            return True

        cnt = 0
        for i in self.dct["diff_list"]:
            if i > 0:
                cnt += i
            if cnt > self.dct["groups_with_diff_1"]:
                return True

        return False

    def _print_result(self):
        print(self.dct["diff_list"])
        self.total_solutions += 1
        for opt in range(1, self.dct["available_options"]+1):
            kids = [kid for kid, option in self.dct["list"] if opt == option]
            print(f"{self.df.columns[opt]}: {kids}")
        print("\n")

    def _algorithm(self, depth: int):
        for opt in self.opts[depth]:
            new_tuple = (self.df[self.df.columns[0]][depth], opt)
            self.dct["list"].append(new_tuple)
            self.dct["diff_list"][opt-1] += 1
            if not self._cut():
                if depth == len(self.df)-1:
                    self._print_result()
                    yield
                else:
                    yield from self._algorithm(depth+1)
            self.dct["list"].remove(new_tuple)
            self.dct["diff_list"][opt - 1] -= 1

    def iter_arrangements(self):
        yield from self._algorithm(0)

    def _calculate_solution_space(self):
        total = 0
        last = 1
        for opt_list in self.opts:
            last *= len(opt_list)
            total += last
        return total

    def print_solution_space(self):
        print(f"{self.total_possible_solutions:,} possibilities to arrange the kids with their chosen options!")

    def print_found_solutions(self):
        print(f"found {self.total_solutions:,} ({100*self.total_solutions/self.total_possible_solutions:.2f}%) solutions out of {self.total_possible_solutions:,} possible solutions!")


log_level = {
    4: logging.DEBUG,
    3: logging.INFO,
    2: logging.WARNING,
    1: logging.ERROR,
}

app = typer.Typer()

@app.command()
def kids_group_planner(
        path: Annotated[str, typer.Argument(help=".csv file path")],
        threshold: Annotated[int, typer.Option(help="Set threshold only if no solution has been found! Increment by 1 otherwise solution space gets huge!")] = None,
        debug: Annotated[int, typer.Option(min=1, max=4, help="Debug lvl [4=Debug, 3=Info, 2=Warning, 1=Error]")] = 1,
):
    """
    Takes a .csv list of x kids which have each ticked between 1 and y options and assigns them into equally sized groups.

    The .csv's file structure is as follow:
    Name,Option 1,Option 2,Option 3,Option 5, ..., Option x

    The First column is the name of the kid. The first and surname have to be in the same column.

    All other columns are considered options, they can have whatever name you want to give them.

    Every option column, which is not empty, is considered ticked or chosen and will be taken into account for the grouping.

    If it does not find an optimal solution, you can adjust the threshold value.
    Increase it in single steps until it finds a solution.
    """
    logging.basicConfig(level=log_level[debug], format='%(message)s')

    path = Path(path)
    planner = NancysKidsPlanner(path, threshold)
    planner.print_solution_space()

    try:
        for _ in planner.iter_arrangements():
            input("Press enter to get next or ctrl + c to quit\n")
    except(KeyboardInterrupt):
        print("\nquit!")

    planner.print_found_solutions()


if __name__ == "__main__":
    app()
