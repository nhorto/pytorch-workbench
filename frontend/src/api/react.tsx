/**
 * React glue: <WbProvider> owns one client, store and live connection; components read state
 * with useWb(selector) and run workflows with useDeps().
 */
import { createContext, useContext, useEffect, useMemo, useSyncExternalStore, type ReactNode } from "react";
import { refreshHistory, refreshRuns, type Deps } from "./actions";
import { WbClient, readToken } from "./client";
import { LiveConnection } from "./live";
import { createStore, messageAction, type Store, type WbState } from "./store";

interface WbContext {
  store: Store;
  deps: Deps;
  live: LiveConnection;
}

const Context = createContext<WbContext | null>(null);

export interface WbProviderProps {
  children: ReactNode;
  /** Defaults: same origin, the token from index.html. */
  client?: WbClient;
  store?: Store;
  /** Off for tests and static previews. */
  connect?: boolean;
}

export function WbProvider({ children, client, store, connect = true }: WbProviderProps) {
  const value = useMemo<WbContext>(() => {
    const theClient = client ?? new WbClient({ token: readToken() });
    const theStore = store ?? createStore();
    const deps: Deps = { client: theClient, getState: theStore.getState, dispatch: theStore.dispatch };
    const report = (error: unknown) =>
      theStore.dispatch({ type: "notice", kind: "error", text: (error as Error).message });
    const live = new LiveConnection({
      wsUrl: () => theClient.liveUrl(),
      sseUrl: () => theClient.eventsUrl(),
      onState: (info) => theStore.dispatch({ type: "connection", info }),
      onMessage: (message) => {
        const action = messageAction(message);
        if (action) theStore.dispatch(action);
        if (message.type === "hello") {
          // Whatever happened while we were away: history and runs are not in the hello.
          refreshHistory(deps).catch(report);
          refreshRuns(deps).catch(report);
        }
      },
    });
    return { store: theStore, deps, live };
  }, [client, store]);

  useEffect(() => {
    if (!connect) return undefined;
    value.live.start();
    const online = () => value.live.reconnectNow();
    window.addEventListener("online", online);
    return () => {
      window.removeEventListener("online", online);
      value.live.stop();
    };
  }, [value, connect]);

  return <Context.Provider value={value}>{children}</Context.Provider>;
}

function useWbContext(): WbContext {
  const context = useContext(Context);
  if (!context) throw new Error("useWb outside <WbProvider>");
  return context;
}

/** A slice of the state; re-renders when it changes (by reference). */
export function useWb<T>(selector: (state: WbState) => T): T {
  const { store } = useWbContext();
  return useSyncExternalStore(store.subscribe, () => selector(store.getState()));
}

/** The client, getState and dispatch, for the workflows in actions.ts. */
export function useDeps(): Deps {
  return useWbContext().deps;
}

export function useLive(): LiveConnection {
  return useWbContext().live;
}
