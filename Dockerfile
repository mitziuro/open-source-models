# syntax=docker/dockerfile:1
FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /build
COPY serving/pom.xml pom.xml
COPY serving/src src
RUN --mount=type=cache,target=/root/.m2 mvn -B -Pgpu verify

FROM nvidia/cuda:12.5.1-cudnn-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-21-jre-headless && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV JAVA_TOOL_OPTIONS="-Xms128m -Xmx2g" OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false GPU_REQUIRED=true DJL_CACHE_DIR=/tmp/djl
COPY --from=build /build/target/open-source-model-server-*.jar /app/app.jar
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "/app/app.jar"]
