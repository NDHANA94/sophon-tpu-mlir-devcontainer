FROM sophgo/tpuc_dev:v3.4


ENV TERM=xterm-256color

# Volume
VOLUME /workspace
# Workspace
WORKDIR /workspace


# install tpu-mlir and its dependencies
RUN pip install tpu_mlir tpu_mlir[all] 

ENV PATH=/home/${USERNAME}/.local/bin:${PATH}

USER ${USERNAME}
CMD ["bash"]