# Present so pytest inserts the repository root onto sys.path (its default
# "prepend" import mode), which lets the flat modules in this repository
# (drl_trainer, ntn_link_budget, baselines, ...) import each other by bare name
# when the test suite runs. No fixtures are defined here intentionally.
