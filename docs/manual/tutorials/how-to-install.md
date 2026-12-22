---
description: "Install SCALE on Ubuntu, Rocky Linux or RHEL from packages, or on other Linux distributions from a tarball."
---

# Install SCALE

Select your operating system and version below to see installation instructions.

You can also [use SCALE with Docker](./how-to-use-with-docker.md).

No root access? Use the tarball distribution.

=== "Ubuntu"

    {% for deb_os in [{"version": "22.04", "codename": "jammy"}, {"version": "24.04", "codename": "noble"}] %}

    === "{{deb_os.version}}"

        Set up the SCALE repository, if you haven't already:

        ```bash
        # Add the scale deb repos.
        wget https://pkgs.scale-lang.com/deb/dists/{{deb_os.codename}}/main/binary-all/scale-repos.deb
        sudo apt install ./scale-repos.deb

        # Update package list
        sudo apt update
        ```

        Then, install the SCALE package:

        ```
        sudo apt install {{ scale_pkgname }}
        ```

    {% endfor %}

=== "Rocky/RHEL"

    {% for rpm_os in [{"version": "9", "appstream": false}, {"version": "8", "appstream": true}] %}
    === "{{ rpm_os.version }}"

        Set up the SCALE repository, if you haven't already:

        ```bash
        # Add the scale rpm repos.
        sudo dnf install https://pkgs.scale-lang.com/rpm/el{{ rpm_os.version }}/main/scale-repos.rpm
        ```

        Then, install the SCALE package:

        ```
        # Install SCALE
        sudo dnf install {{ scale_pkgname }}
        ```

        {% if rpm_os.appstream %}
        Note that on this version, we use a GCC version from the AppStream repositories.
        These are enabled by default, but if you have disabled them you will need to re-enable them to use SCALE.
        You can find out more information about AppStream repositories [here](https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/8/html/package_manifest/appstream-repository).
        {% endif %}

    {% endfor %}

=== "Other Distros (tarball)"

    Download and extract the SCALE tarball:

    ```bash
    # Download the tarball
    wget https://pkgs.scale-lang.com/tar/{{scale_pkgname}}-latest-amd64.tar.xz
    # Extract it to the current directory
    tar xf {{scale_pkgname}}-latest-amd64.tar.xz
    ```


## Post-installation steps

Ensure that your user can access your GPU:

```sh
sudo usermod -a -G render,video $LOGNAME
```

You may also need to restart for all changes to apply, especially if you have just installed or updated the AMDGPU kernel module.

## Installation Troubleshooting

### I'm not able to set up the SCALE repository

  - To follow the installation instructions above, you will need to install `wget` and `tar`.
    This is installed by default on many systems, and usually available in your system package manager otherwise.
  - If you're still unable to download the repository setup package (`scale-repos.deb` / `scale-repos.rpm`), check your internet connection.
  - If you're unable to install the repository setup package, you may have manually added the repository previously. If so, these files can be safely overwritten when prompted by your package manager.

### I get an error related to `amdgpu-dkms`

AMD's kernel modules are only supported on certain kernels. If your system uses a very out of date kernel, you may need to upgrade it in order to build it correctly.

### I get file conflicts when installing the SCALE package

This is usually caused by a previous manual installation of SCALE, or a different version of SCALE installed on the same system. Currently, only one version of SCALE can be installed at once.

### I'm still stuck!

[Get help](../../contact/join-our-discord.md).
