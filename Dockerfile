FROM mcr.microsoft.com/dotnet/sdk:8.0-bookworm-slim AS runtime

USER root
# Bookworm supplies Python 3.11 and a matching Chromium/ChromeDriver pair.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 python3-pip python-is-python3 chromium chromium-driver \
        ca-certificates fonts-liberation && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt --break-system-packages

RUN dotnet workload update

USER app
WORKDIR /app
ENV PATH="$PATH:/home/app/.dotnet/tools"
COPY --chown=app:app . /app

# Only the persistent pipeline service runs the IDX desktop. Other services
# select the runtime target and keep their existing application commands.
FROM runtime AS idx
USER root
RUN apt-get update && \
    apt-get install -y --no-install-recommends xvfb x11vnc novnc websockify supervisor && \
    rm -rf /var/lib/apt/lists/* && \
    mkdir -p /home/app/idx-chrome-profile && \
    chown -R app:app /home/app/idx-chrome-profile

COPY fetchForeignFlowAndNonRegularData/novnc_initialization/ /opt/idx/
ENV DISPLAY=:99 \
    CHROME_BINARY=/usr/bin/chromium \
    CHROMEDRIVER_PATH=/usr/bin/chromedriver \
    CHROME_DISABLE_SANDBOX=1 \
    IDX_PROFILE_DIR=/home/app/idx-chrome-profile \
    PYTHONPATH=/opt:/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Jakarta

USER app
EXPOSE 7900
ENTRYPOINT ["python", "-m", "idx.main", "container"]
CMD ["supervisord", "-c", "/opt/idx/supervisord.conf"]
