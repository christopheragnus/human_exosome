FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e
ARG SNAPSHOT=20261125T000000Z
ARG COMBFOLD_REV=f16de0376075df310f20fe75ef4fb64b4422e55b
RUN rm /etc/apt/sources.list.d/debian.sources && \
    echo "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/${SNAPSHOT}/ bookworm main" > /etc/apt/sources.list && \
    echo "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/${SNAPSHOT}/ bookworm-security main" >> /etc/apt/sources.list && \
    apt-get -o Acquire::Retries=2 update && \
    apt-get install -y --no-install-recommends ca-certificates git g++ make libboost-program-options-dev python3-biopython python3-scipy && \
    rm -rf /var/lib/apt/lists/*
RUN git init /opt/CombFold && git -C /opt/CombFold fetch --depth=1 https://github.com/dina-lab3D/CombFold.git "${COMBFOLD_REV}" && \
    git -C /opt/CombFold checkout --detach FETCH_HEAD && \
    test "$(git -C /opt/CombFold rev-parse HEAD)" = "${COMBFOLD_REV}" && \
    make -j2 -C /opt/CombFold/CombinatorialAssembler BOOST_INCLUDE=/usr/include BOOST_LIB=/usr/lib && \
    test -x /opt/CombFold/CombinatorialAssembler/AF2trans.out && \
    test -x /opt/CombFold/CombinatorialAssembler/CombinatorialAssembler.out
WORKDIR /work
ENTRYPOINT ["python3", "/opt/CombFold/scripts/run_on_pdbs.py"]
