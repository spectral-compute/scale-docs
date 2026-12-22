import subprocess

# Find the current git branch to choose stable or unstable variation.
g = subprocess.run(["git", "branch", "--show-current"], capture_output=True)
current_branch = g.stdout.decode("utf-8")[:-1]

# The version of LLVM we're based on. Used when we link to their documentatio.
current_llvm_version = "23.1.4"

print("Current branch: " + current_branch)


def define_env(env):
    env.variables["branch"] = current_branch

    scale_pkgname = "scale"

    if "unstable" in current_branch:
        scale_pkgname += "-unstable"

    env.variables["scale_pkgname"] = scale_pkgname
    env.variables["current_llvm_version"] = current_llvm_version

    @env.macro
    def checksum(url):
        g = subprocess.run(["curl", url + ".sha512"], capture_output=True)
        return g.stdout.decode("utf-8").split(" ")[0]
