FROM sophgo/tpuc_dev:v3.4


ENV TERM=xterm-256color





# install tpu-mlir and its dependencies
RUN pip install tpu_mlir tpu_mlir[all] 

ENV PATH=/home/${USERNAME}/.local/bin:${PATH}

# Copy scripts to a temporary location (not /workspace as it will be mounted)
RUN mkdir -p /opt/model_transformer
COPY export_bmodel.py /opt/model_transformer/export_bmodel.py
COPY config.yaml /opt/model_transformer/config.yaml

# Workspace
WORKDIR /workspace

USER ${USERNAME}
CMD ["bash"]